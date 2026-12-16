from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
GROUPS = ROOT / "data_preprocess/exp_ctrl_group"
OUTPUT = GROUPS / "log2fc_data"


def arm(signal, meta, batch, treatment):
    rows = meta.loc[meta.experimental_batch.eq(batch) & meta.treatment.eq(treatment)]
    rows = rows.sort_values("repeat_from_run_name")
    if rows.repeat_from_run_name.tolist() != [1, 2, 3]:
        raise ValueError(f"Expected three replicates for {batch} {treatment}")
    raw = signal.loc[:, rows.run]
    values = raw.replace("NA", np.nan).apply(pd.to_numeric, errors="raise")
    if np.isinf(values.to_numpy()).any() or values.lt(0).any().any():
        raise ValueError("Invalid normalized intensity")
    positive = values.gt(0)
    n = positive.sum(axis=1)
    mean_log2 = np.log2(values.where(positive)).mean(axis=1).where(n >= 2)
    return raw, n, mean_log2


def main():
    signal = pd.read_csv(ROOT / "data_preprocess/cys_run_signal/site_run_normalised_sum.tsv",
                         sep="\t", index_col="site_id", dtype=str, keep_default_na=False)
    genes = pd.read_csv(GROUPS / "raw_data/IDA.tsv", sep="\t", index_col="site_id",
                        usecols=["site_id", "gene_symbol"], dtype=str, keep_default_na=False)
    if not (genes.index.is_unique and signal.index.is_unique
            and set(genes.index) == set(signal.index)):
        raise ValueError("Site annotation differs from the signal matrix")
    meta = pd.read_csv(ROOT / "meta_data/run_experimental_batches.tsv", sep="\t")
    targets = meta.loc[meta.experimental_batch.eq("group3"), "treatment"].unique()
    if set(targets) != {"indole", "5HI", "I3CA", "IPA", "CIA"} or not meta.run.is_unique:
        raise ValueError("Unexpected batch design")
    ctrl1, n1, baseline1 = arm(signal, meta, "group1", "Ctrl")
    ctrl5, n5, baseline5 = arm(signal, meta, "group5", "Ctrl")
    sensitivity_dir = OUTPUT / "group3_external_ctrl"
    sensitivity_dir.mkdir(parents=True, exist_ok=True)
    for target in targets:
        exp, ne, treated = arm(signal, meta, "group3", target)
        main_fc = treated - baseline1
        # 单独命名外部对照结果，显著性分析仍只读取 *_ctrl_log2fc.tsv。
        primary = pd.concat([genes.reindex(signal.index), ctrl1, exp], axis=1).assign(
            n_ctrl_positive=n1, n_exp_positive=ne, ctrl_mean_log2=baseline1,
            exp_mean_log2=treated, log2fc=main_fc, experimental_batch="group3",
            reference_ctrl_batch="group1", comparison_type="external_control")
        primary.to_csv(OUTPUT / f"{target}_g1ctrl_log2fc.tsv", sep="\t", na_rep="NA")
        alt_fc = treated - baseline5
        both = main_fc.notna() & alt_fc.notna()
        # 方向按两倍效应阈值分类，缺少任一对照时保留 NA。
        def direction(effect):
            return np.select([effect <= -1, effect >= 1], [-1, 1], default=0)

        a, b = direction(main_fc), direction(alt_fc)
        status = pd.Series(np.select(
            [(a == -1) & (b == -1), (a == 1) & (b == 1), (a == 0) & (b == 0)],
            ["both_decreased", "both_increased", "both_within_twofold"],
            default="reference_sensitive"), index=signal.index).where(both)
        result = pd.concat([genes.reindex(signal.index), ctrl1, exp, ctrl5], axis=1)
        result = result.assign(n_exp_positive=ne, n_g1_ctrl_positive=n1, n_g5_ctrl_positive=n5,
                               exp_mean_log2=treated, g1_ctrl_mean_log2=baseline1,
                               g5_ctrl_mean_log2=baseline5, log2fc_vs_g1_ctrl=main_fc,
                               log2fc_vs_g5_ctrl=alt_fc, reference_agreement=status)
        path = sensitivity_dir / f"{target}_external_ctrl_log2fc.tsv"
        result.to_csv(path, sep="\t", na_rep="NA")
        print(target, main_fc.count(), alt_fc.count(), both.sum(),
              int((status == "both_decreased").sum()), int((status == "reference_sensitive").sum()))


if __name__ == "__main__":
    main()
