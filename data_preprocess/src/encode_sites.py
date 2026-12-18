import hashlib

import numpy as np
import pandas as pd
import torch
from Bio.Data.IUPACData import protein_letters
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from transformers import EsmForMaskedLM, EsmTokenizer


MODEL = "biohub/esm2_t6_8M_UR50D"
REVISION = "c731040fcd8d73dceaa04b0a8e6329b345b0f5df"
CHECKSUM = "24c5fa474c48f3b754b86efe752d5f189d2bcd88190fa2270fc92b2ef3034189"


def encode_site_windows(sites, model_dir=None):
    source = model_dir or MODEL
    options = dict(revision=REVISION, local_files_only=model_dir is not None)
    if model_dir:
        with (model_dir / "model.safetensors").open("rb") as weights:
            if hashlib.file_digest(weights, "sha256").hexdigest() != CHECKSUM:
                raise ValueError("Unexpected ESM-2 checkpoint digest")
    tokenizer = EsmTokenizer.from_pretrained(source, **options)
    pretrained, loading = EsmForMaskedLM.from_pretrained(source, output_loading_info=True, **options)
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError(f"Incomplete pretrained weights: {loading}")
    model = pretrained.esm.eval()
    torch.set_num_threads(4)
    embeddings = []
    cys_token = tokenizer.convert_tokens_to_ids("C")
    with torch.inference_mode():
        for start in range(0, len(sites), 64):
            batch = sites.iloc[start:start + 64]
            inputs = tokenizer(batch.window_31.str.join(" ").tolist(), padding=True, return_tensors="pt")
            if inputs.input_ids.eq(tokenizer.unk_token_id).any():
                raise ValueError("Unknown amino acid token")
            if inputs.attention_mask.sum(1).tolist() != (batch.window_31.str.len() + 2).tolist():
                raise ValueError("Token count differs from reference sequence length")
            rows = torch.arange(len(batch))
            # Account for CLS and truncated terminal windows.
            center = torch.from_numpy(batch.upstream_length.to_numpy(copy=True)) + 1
            if not inputs.input_ids[rows, center].eq(cys_token).all():
                raise ValueError("Central token does not encode cysteine")
            hidden = model(**inputs).last_hidden_state
            embeddings.append(hidden[rows, center].numpy())
    embedding = np.concatenate(embeddings)
    if embedding.shape != (len(sites), 320) or not np.isfinite(embedding).all():
        raise ValueError("Invalid ESM-2 embedding matrix")
    return embedding


def sequence_features(sites, model_dir):
    sites = sites.reset_index(drop=True)
    windows = sites.window_31
    sites["window_acidic_fraction"] = windows.str.count("[DE]") / windows.str.len()
    sites["window_basic_fraction"] = windows.str.count("[KRH]") / windows.str.len()
    sites["window_gravy"] = [ProteinAnalysis(w).gravy() if set(w) <= set(protein_letters)
                             else np.nan for w in windows]
    embedding = encode_site_windows(sites, model_dir)
    columns = [f"esm2_{i:03d}" for i in range(embedding.shape[1])]
    return pd.concat([sites, pd.DataFrame(embedding, columns=columns)], axis=1)
