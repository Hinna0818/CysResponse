import json
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.Data.IUPACData import protein_letters
from Bio.SeqUtils.ProtParam import ProteinAnalysis

if __package__:
    from .encode_sites import CHECKSUM, MODEL, REVISION, encode_site_windows
else:
    from encode_sites import CHECKSUM, MODEL, REVISION, encode_site_windows


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data_preprocess/cys_embedding"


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


def main():
    paths = sorted((ROOT / "data_preprocess/exp_ctrl_group/log2fc_data").glob("*_log2fc.tsv"))
    if len(paths) != 23:
        raise ValueError("预期 23 张代谢物比较表")
    ids = set()
    for path in paths:
        col = pd.read_csv(path, sep="\t", usecols=["site_id"]).site_id
        if not col.is_unique or col.isna().any():
            raise ValueError(f"无效位点编号：{path}")
        ids.update(col)
    cols = ["site_id", "sequence_id", "cys_position", "window_31", "upstream_length"]
    chunks = pd.read_csv(ROOT / "uniprot_data/human_cys_sites.tsv", sep="\t",
                         usecols=cols, chunksize=100_000)
    sites = pd.concat(chunk[chunk.site_id.isin(ids)] for chunk in chunks)
    sites = sites.sort_values("site_id").reset_index(drop=True)
    if not sites.site_id.is_unique or set(sites.site_id) != ids:
        raise ValueError("参考序列未唯一覆盖实验位点")
    proteins = pd.read_csv(ROOT / "uniprot_data/protein_sequences.tsv", sep="\t",
                           usecols=["sequence_id", "sequence_version", "sequence_sha256", "sequence"])
    sites = sites.merge(proteins, on="sequence_id", validate="many_to_one", how="left")
    for row in sites.itertuples():
        i = row.cys_position - 1
        if (row.sequence[i] != "C" or row.upstream_length != min(15, i)
                or row.window_31 != row.sequence[max(i - 15, 0):i + 16]):
            raise ValueError(f"窗口与序列不符：{row.site_id}")
    result = sequence_features(sites.drop(columns="sequence"), ROOT / ".environment_check/esm2_t6_8M_UR50D")
    OUTPUT.mkdir(exist_ok=True)
    path = OUTPUT / "cys_sequence_features.parquet"
    staged = path.with_suffix(".parquet.part")
    result.to_parquet(staged, index=False, compression="zstd")
    pd.testing.assert_frame_equal(result, pd.read_parquet(staged))
    staged.replace(path)
    summary = dict(model=MODEL, revision=REVISION, weights_sha256=CHECKSUM, layer=6,
                   window_radius=15, dimensions=320, site_count=len(sites),
                   protein_count=sites.sequence_id.nunique(),
                   gravy_missing=int(result.window_gravy.isna().sum()), inputs=[p.name for p in paths])
    (OUTPUT / "sequence_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
