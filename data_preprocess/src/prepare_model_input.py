import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "data_preprocess/cys_embedding"


def by_site(frame):
    if frame.empty or frame.site_id.isna().any() or not frame.site_id.is_unique:
        raise ValueError("输入为空或 site_id 缺失、重复")
    return frame.set_index("site_id")


def prepare(features, geometry, sites=None):
    config = json.loads((ROOT / "weights/model.json").read_text())
    # 前五列是各个预测头独立学习的投影，推理时由同一组 320 维 ESM-2 输入计算。
    static = config["features"][5:]
    esm = [f"esm2_{i:03d}" for i in range(320)]
    table = by_site(pd.read_parquet(features))
    if sites is not None:
        ids = by_site(pd.read_table(sites, usecols=["site_id"])).index
        table = table.loc[ids]
    ann = table.uniprot_thiol_annotation
    if ann.isna().any():
        raise ValueError("缺少 UniProt 巯基注释，无法编码二硫键状态")
    table["uniprot_is_disulfide"] = ann.eq("disulfide").astype("int8")
    extra = [name for name in static if name not in table]
    geom = by_site(pd.read_table(geometry, usecols=["site_id", *extra]))
    # 有结构但漏行和结构本身缺失需要区分，要求几何表为未映射位点也保留一行。
    table = table.join(geom.loc[table.index], validate="one_to_one")
    return table[esm + static].reset_index()


def main():
    parser = argparse.ArgumentParser(description="将序列和结构特征按 site_id 合并为预测输入")
    parser.add_argument("--features", type=Path, default=FEATURES / "cys_features.parquet")
    parser.add_argument("--geometry", type=Path, default=FEATURES / "all_geometry.tsv")
    parser.add_argument("--sites", type=Path, help="可选的 TSV，site_id 每个位点仅出现一次")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = prepare(args.features, args.geometry, args.sites)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, sep="\t", index=False, na_rep="NA", mode="x")
    print(f"{len(data)} sites -> {args.output}")


if __name__ == "__main__":
    main()
