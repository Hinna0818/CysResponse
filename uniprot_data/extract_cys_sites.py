import csv
import gzip
import hashlib
import json
import platform
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import Bio
from Bio import SeqIO
from lxml import etree


ROOT = Path(__file__).resolve().parent
FILES = {
    "UP000005640_9606.fasta.gz": "main",
    "UP000005640_9606_additional.fasta.gz": "additional",
}
BASE_URL = (
    "https://ftp.uniprot.org/pub/databases/uniprot/current_release/"
    "knowledgebase/reference_proteomes/Eukaryota/UP000005640/"
)
FLANK = 15
ALPHABET = set("ACDEFGHIKLMNPQRSTVWYBXZJUO")


def digest_file(path, algorithm):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def main():
    metadata = etree.parse(str(ROOT / "RELEASE.metalink"))
    ns = {"m": "http://www.metalinker.org/"}
    release = metadata.findtext("m:version", namespaces=ns)
    if not release:
        raise ValueError("官方清单缺少版本号")

    manifest = {}
    for filename in FILES:
        path = ROOT / filename
        node = metadata.find(f"m:files/m:file[@name='{filename}']", namespaces=ns)
        if node is None:
            raise ValueError(f"官方清单缺少文件：{filename}")
        expected_size = int(node.findtext("m:size", namespaces=ns))
        expected_md5 = node.findtext("m:verification/m:hash[@type='md5']", namespaces=ns)
        observed_md5 = digest_file(path, "md5")
        if path.stat().st_size != expected_size or observed_md5 != expected_md5:
            raise ValueError(f"文件大小或 MD5 校验失败：{filename}")
        manifest[filename] = {
            "url": BASE_URL + filename,
            "bytes": expected_size,
            "md5": observed_md5,
            "sha256": digest_file(path, "sha256"),
            "official_checksum_passed": True,
        }

    sequences = {}
    duplicate_records = 0
    for filename, sequence_set in FILES.items():
        counts = Counter()
        # 使用 Biopython 解析压缩 FASTA，保留原始序列坐标。
        with gzip.open(ROOT / filename, "rt", encoding="utf-8") as handle:
            for record in SeqIO.parse(handle, "fasta"):
                namespace, sequence_id, entry_name = record.id.split("|")
                if namespace not in {"sp", "tr"} or not entry_name:
                    raise ValueError(f"不支持的 UniProt 标识：{record.id}")
                sequence = str(record.seq)
                if not sequence or set(sequence) - ALPHABET:
                    raise ValueError(f"蛋白质序列含有不支持的字符：{sequence_id}")
                taxon = re.search(r"\bOX=(\d+)", record.description)
                if taxon is None or taxon.group(1) != "9606":
                    raise ValueError(f"记录没有明确的人类物种注释：{sequence_id}")
                isoform = re.fullmatch(r"(.+)-(\d+)", sequence_id)
                protein_id = isoform.group(1) if isoform else sequence_id
                isoform_id = sequence_id if isoform else ""
                gene = re.search(r"\bGN=(\S+)", record.description)
                version = re.search(r"\bSV=(\d+)", record.description)
                counts["fasta_records"] += 1
                counts["cys_occurrences"] += sequence.count("C")
                counts["amino_acids"] += len(sequence)
                counts["explicit_isoform_records"] += bool(isoform)
                counts["records_without_cys"] += "C" not in sequence
                if sequence_id in sequences:
                    old = sequences[sequence_id]
                    if old["sequence"] != sequence:
                        raise ValueError(f"同一序列编号对应不同序列：{sequence_id}")
                    old["source_files"].add(filename)
                    old["sequence_sets"].add(sequence_set)
                    duplicate_records += 1
                    continue
                sequences[sequence_id] = {
                    "protein_id": protein_id,
                    "isoform_id": isoform_id,
                    "gene": gene.group(1) if gene else "",
                    "reviewed": namespace == "sp",
                    "sequence_version": version.group(1) if version else "",
                    "sequence": sequence,
                    "sequence_sha256": hashlib.sha256(sequence.encode("ascii")).hexdigest(),
                    "source_files": {filename},
                    "sequence_sets": {sequence_set},
                }
        manifest[filename].update(counts)
        print(f"{filename}: {dict(counts)}", flush=True)

    site_columns = [
        "site_id", "protein_id", "isoform_id", "sequence_id", "cys_position",
        "upstream_15", "downstream_15", "window_31", "upstream_length",
        "downstream_length", "protein_length", "sequence_set", "source_file",
    ]
    sequence_columns = [
        "sequence_id", "protein_id", "isoform_id", "gene", "reviewed",
        "sequence_version", "protein_length", "cys_count", "sequence_sha256",
        "sequence_set", "source_file", "sequence",
    ]
    totals = Counter()
    source_site_counts = Counter()
    with (
        (ROOT / "human_cys_sites.tsv").open("w", encoding="utf-8", newline="") as sites_handle,
        (ROOT / "protein_sequences.tsv").open("w", encoding="utf-8", newline="") as seq_handle,
    ):
        sites_writer = csv.writer(sites_handle, delimiter="\t", lineterminator="\n")
        seq_writer = csv.writer(seq_handle, delimiter="\t", lineterminator="\n")
        sites_writer.writerow(site_columns)
        seq_writer.writerow(sequence_columns)
        for sequence_id in sorted(sequences):
            item = sequences[sequence_id]
            sequence = item["sequence"]
            sequence_set = ";".join(sorted(item["sequence_sets"]))
            source_file = ";".join(sorted(item["source_files"]))
            seq_writer.writerow([
                sequence_id, item["protein_id"], item["isoform_id"], item["gene"],
                item["reviewed"], item["sequence_version"], len(sequence), sequence.count("C"),
                item["sequence_sha256"], sequence_set, source_file, sequence,
            ])
            totals["sequences"] += 1
            totals["explicit_isoform_sequences"] += bool(item["isoform_id"])
            totals["sequences_without_cys"] += "C" not in sequence
            for index, residue in enumerate(sequence):
                if residue != "C":
                    continue
                upstream = sequence[max(0, index - FLANK):index]
                downstream = sequence[index + 1:index + 1 + FLANK]
                window = upstream + "C" + downstream
                sites_writer.writerow([
                    f"{sequence_id}_C{index + 1}", item["protein_id"], item["isoform_id"],
                    sequence_id, index + 1, upstream, downstream, window, len(upstream),
                    len(downstream), len(sequence), sequence_set, source_file,
                ])
                totals["cys_sites"] += 1
                totals["sites_with_short_upstream"] += len(upstream) < FLANK
                totals["sites_with_short_downstream"] += len(downstream) < FLANK
                totals["sites_with_full_window"] += len(window) == 31
                totals["sites_on_explicit_isoforms"] += bool(item["isoform_id"])
                source_site_counts[sequence_set] += 1

    expected_sites = sum(item["sequence"].count("C") for item in sequences.values())
    if totals["cys_sites"] != expected_sites:
        raise ValueError("输出位点数与输入序列中 C 的计数不一致")
    totals["protein_accessions"] = len({item["protein_id"] for item in sequences.values()})
    totals["duplicate_sequence_id_records_merged"] = duplicate_records
    outputs = {
        filename: {
            "bytes": (ROOT / filename).stat().st_size,
            "sha256": digest_file(ROOT / filename, "sha256"),
        }
        for filename in ("human_cys_sites.tsv", "protein_sequences.tsv")
    }
    summary = {
        "uniprot_release": release,
        "proteome_id": "UP000005640",
        "taxonomy_id": 9606,
        "processed_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "biopython": Bio.__version__,
        "flank_length": FLANK,
        "coordinate_system": "1-based, relative to each FASTA sequence",
        "terminal_policy": "truncate to available residues; no padding",
        "isoform_policy": "explicit accession suffix only; blank otherwise; no inferred -1",
        "deduplication": "same full sequence identifier and identical sequence only",
        "input_files": manifest,
        "totals": dict(totals),
        "sites_by_sequence_set": dict(source_site_counts),
        "outputs": outputs,
    }
    (ROOT / "extraction_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"release": release, "totals": dict(totals)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
