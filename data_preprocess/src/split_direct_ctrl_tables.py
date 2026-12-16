import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SIGNAL = ROOT / "data_preprocess/cys_run_signal"
OUT = ROOT / "data_preprocess/exp_ctrl_group/raw_data"


def ordered_runs(group):
    rows = group.sort_values("repeat_from_run_name")
    if rows.repeat_from_run_name.tolist() != [1, 2, 3]:
        raise ValueError("Expected three distinct replicates")
    return rows.run.tolist()


def add_detection_columns(table, ctrl, sample):
    values = table[[*ctrl, *sample]].replace("NA", np.nan).astype(float)
    if np.isinf(values.to_numpy()).any() or values.lt(0).any().any():
        raise ValueError("Invalid normalized intensity")
    positive = values.gt(0)
    c = positive[ctrl].sum(axis=1)
    e = positive[sample].sum(axis=1)
    eligible = c.ge(2) & e.ge(2)
    logs = np.log2(values.where(positive))
    effect = logs[sample].mean(axis=1) - logs[ctrl].mean(axis=1)
    status = np.select(
        [eligible, c.gt(0) & e.gt(0), c.ge(2) & e.eq(0), c.eq(1) & e.eq(0), c.eq(0) & e.gt(0)],
        ["quantifiable", "descriptive_only", "ctrl_only_replicated", "ctrl_only_single", "exp_only"],
        default="neither_positive",
    )
    return table.assign(n_ctrl_positive=c, n_exp_positive=e, detection_status=status,
                        observed_log2fc=effect, training_log2fc=effect.where(eligible))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ctrl-date", required=True, help="与位点定量步骤一致的 Ctrl 日期 YYYYMMDD")
    args = parser.parse_args()
    if len(args.ctrl_date) != 8 or not args.ctrl_date.isdigit():
        parser.error("--ctrl-date 需要八位数字")
    # 使用字符串读取，保留原表的小数精度、实测零和 NA。
    raw = pd.read_csv(SIGNAL / "site_run_normalised_sum.tsv", sep="\t", dtype=str, keep_default_na=False)
    meta = pd.read_csv(ROOT / "meta_data/run_experimental_batches.tsv", sep="\t")
    if not raw.site_id.is_unique or not meta.run.is_unique or set(raw.columns[1:]) != set(meta.run):
        raise ValueError("Site or run identifiers differ from the run inventory")
    known = pd.read_csv(SIGNAL / f"cys_site_intensity_final_ctrl_{args.ctrl_date}.tsv", sep="\t",
                        usecols=["site_id", "gene_symbol"]).set_index("site_id")
    reference = pd.read_csv(ROOT / "uniprot_data/protein_sequences.tsv", sep="\t",
                            usecols=["sequence_id", "gene", "sequence_set"])
    genes = reference.loc[reference.sequence_set.eq("main")].set_index("sequence_id", verify_integrity=True).gene
    accessions = raw.site_id.str.rsplit("_C", n=1).str[0]
    symbols = raw.site_id.map(known.gene_symbol).fillna(accessions.map(genes))
    raw.insert(1, "gene_symbol", symbols)
    OUT.mkdir(parents=True, exist_ok=True)
    by_run = meta.loc[meta.experimental_batch.isin(["group1", "group5"])]
    exp = by_run.loc[by_run.condition.eq("Exp")]
    if len(exp.treatment.unique()) != 9 or exp.groupby("treatment").experimental_batch.nunique().max() != 1:
        raise ValueError("Unexpected direct treatment design")
    with TemporaryDirectory(prefix=".cys-build-", dir=OUT.parent) as staging:
        for (batch, treatment), rows in exp.groupby(["experimental_batch", "treatment"]):
            ctrl = ordered_runs(by_run.loc[by_run.experimental_batch.eq(batch) & by_run.condition.eq("Ctrl")])
            sample = ordered_runs(rows)
            table = add_detection_columns(raw[["site_id", "gene_symbol", *ctrl, *sample]], ctrl, sample)
            path = Path(staging) / f"{treatment}.tsv"
            table.to_csv(path, sep="\t", index=False, na_rep="NA")
            saved = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
            pd.testing.assert_frame_equal(saved, table.astype("string").fillna("NA"), check_dtype=False)
        for path in Path(staging).glob("*.tsv"):
            path.replace(OUT / path.name)


if __name__ == "__main__":
    main()
