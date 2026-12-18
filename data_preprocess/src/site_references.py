import gzip
import hashlib
import json
import re
import tarfile
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .build_cys_structure import ARCHIVE_BYTES
from .encode_sites import CHECKSUM, MODEL, REVISION


ARCHIVE = "UP000005640_9606_HUMAN_v6.tar"
ESM_DIR = MODEL.split("/")[-1]
ESM_FILES = {
    "model.safetensors": CHECKSUM,
    "config.json": "facb9355e8252149f6f99dff5fd1e32e890c3c655362b261d0c81cd6b5839c85",
    "special_tokens_map.json": "3aedcd4211c0d43aec4e607ff60a63255f3174ead795e997350f09a5f8cd9ee1",
    "tokenizer_config.json": "7e9161ecdb548ec45a41cbc6b24aa4476fdd418461f491c4207baa99419a29ad",
    "vocab.txt": "0b82cc0a7c7cf9e567b1e5892d793285b9fbae822c964ca48696f7db44598e03",
}


def http_session():
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def fetch(session, url, path, *, allow_missing=False, digest=None):
    if path.exists():
        data = path.read_bytes()
    else:
        response = session.get(url, timeout=(15, 90))
        if allow_missing and response.status_code == 404:
            return None
        response.raise_for_status()
        data = response.content
    if digest and hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"ESM-2 checksum mismatch: {path}")
    if path.suffix == ".json":
        json.loads(data)
    if path.suffix == ".pdb" and b"\nATOM  " not in data:
        raise ValueError(f"Invalid AlphaFold PDB: {path.name}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as staged:
            staged.write(data)
        Path(staged.name).replace(path)
    return data


def download_encoder(session, cache):
    folder = cache / ESM_DIR / REVISION
    for name, digest in ESM_FILES.items():
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
        fetch(session, url, folder / name, digest=digest)
    return folder


def online_sequences(session, cache, accessions):
    entries = []
    sequences = {}
    for acc in accessions:
        url = f"https://rest.uniprot.org/uniprotkb/{acc}.json?fields=accession,sequence,ft_disulfid,ft_binding"
        entry = json.loads(fetch(session, url, cache / "uniprot" / f"{acc}.json"))
        if entry.get("primaryAccession") != acc:
            raise ValueError(f"UniProt accession mismatch for {acc}. Check the isoform.")
        sequences[acc] = entry["sequence"]["value"]
        entries.append(entry)
    return sequences, entries


def online_models(session, cache, accessions):
    for acc in accessions:
        folder = cache / "alphafold"
        data = fetch(session, f"https://alphafold.ebi.ac.uk/api/prediction/{acc}",
                     folder / f"{acc}.json", allow_missing=True)
        # Only a missing entry is optional. Download errors must propagate.
        if data is None:
            continue
        entries = json.loads(data)
        if not isinstance(entries, list):
            raise ValueError(f"Invalid AlphaFold response for {acc}")
        models = set()
        for entry in entries:
            name = entry["modelEntityId"]
            if not re.fullmatch(rf"AF-{re.escape(acc)}-F[0-9]+", name):
                continue
            if 6 in entry["allVersions"]:
                models.add(f"{name}-model_v6")
        for name in sorted(models):
            url = f"https://alphafold.ebi.ac.uk/files/{name}.pdb"
            pdb = fetch(session, url, folder / f"{name}.pdb")
            yield acc, name, gzip.compress(pdb, mtime=0)


def local_sequences(root, accessions):
    path = root / "uniprot_data/protein_sequences.tsv"
    sequences = {}
    columns = ["sequence_id", "sequence", "sequence_sha256"]
    for chunk in pd.read_table(path, usecols=columns, chunksize=20000):
        for row in chunk[chunk.sequence_id.isin(accessions)].itertuples():
            if row.sequence_id in sequences:
                raise ValueError(f"Duplicate sequence: {row.sequence_id}")
            if hashlib.sha256(row.sequence.encode()).hexdigest() != row.sequence_sha256:
                raise ValueError(f"Sequence checksum mismatch: {row.sequence_id}")
            sequences[row.sequence_id] = row.sequence
    missing = set(accessions) - sequences.keys()
    if missing:
        raise ValueError(f"Missing local sequences: {sorted(missing)}")
    with gzip.open(root / ".environment_check/human_binding_disulfide.json.gz", "rt") as handle:
        entries = [e for e in json.load(handle)["results"] if e["primaryAccession"] in sequences]
    return sequences, entries


def local_models(folder, accessions):
    path = folder / ARCHIVE
    if path.stat().st_size != ARCHIVE_BYTES:
        raise ValueError(f"Unexpected AlphaFold v6 archive size: {path}")
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            match = re.fullmatch(r"(AF-(.+)-F\d+-model_v6)\.pdb\.gz", member.name)
            if match and match[2] in accessions:
                yield match[2], match[1], archive.extractfile(member).read()
