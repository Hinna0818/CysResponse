import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit


WEIGHTS = Path(__file__).resolve().parent / "weights"
ESM = [f"esm2_{i:03d}" for i in range(320)]
GROUPS = {"G1": ["IDA", "I3S"], "G5": ["5HTP", "CAA", "CDCA", "DCA", "FA"]}
MODELS = ["Decomp_ens5", "DecompPair_ens5"]
SEEDS = [42, 43, 44, 45, 46]
COMPACT = ["esm2_ridge_log2fc", "esm2_logreg_down", "esm2_pls1", "esm2_pls2", "esm2_pls3"]


def check_weights():
    tasks = [task for group in GROUPS.values() for task in group]
    tags = [*GROUPS, *(f"{model}_{task}" for model in MODELS for task in tasks)]
    expected = {"model.json", *(f"{head}.npz" for head in [*GROUPS, *tasks]),
                *(f"{tag}_{seed}.txt" for tag in tags for seed in SEEDS)}
    lines = (WEIGHTS / "SHA256SUMS").read_text().splitlines()
    hashes = {name: sha for sha, name in (line.split() for line in lines)}
    if hashes.keys() != expected or len(lines) != len(expected):
        raise ValueError("权重清单缺项、重复或包含未知文件")
    for name, sha in hashes.items():
        if hashlib.sha256((WEIGHTS / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"权重校验失败 {name}")
    cfg = json.loads((WEIGHTS / "model.json").read_text())
    if (cfg["groups"] != GROUPS or cfg["models"] != MODELS or cfg["seeds"] != SEEDS
            or cfg["features"][:5] != COMPACT or len(set(cfg["features"])) != 25):
        raise ValueError("模型配置不匹配")
    return cfg


def read_sites(path, names):
    columns = ["site_id", *ESM, *names[5:]]
    df = pd.read_table(path, usecols=columns, dtype={col: np.float32 for col in ESM})
    if df.empty or df.site_id.isna().any() or not df.site_id.is_unique:
        raise ValueError("输入为空或 site_id 缺失、重复")
    if not np.isfinite(df[ESM].to_numpy()).all() or not df.uniprot_is_disulfide.isin([0, 1]).all():
        raise ValueError("ESM-2 向量需全部有限，二硫键标记应为 0 或 1")
    if not df.af_plddt.dropna().between(0, 100).all():
        raise ValueError("af_plddt 应在 0 到 100 之间，未映射时填 NA")
    static = df[names[5:]].to_numpy(dtype=np.float32, copy=True)
    if np.isinf(static).any():
        raise ValueError("静态特征中出现无穷值")
    # 20 列静态特征中，末尾 15 列依赖结构。低置信度和缺失结构按训练规则传入 NaN。
    static[~df.af_plddt.ge(50).to_numpy(), 5:] = np.nan
    return df.site_id, df[ESM].to_numpy(dtype=np.float32), static


def project(esm, head):
    # 与训练时 StandardScaler 和 PLS 的 float32 原位变换保持一致。
    with np.load(WEIGHTS / f"{head}.npz", allow_pickle=False) as w:
        z = esm.copy(order="K")
        z -= w["mean"]
        z /= w["scale"]
        ridge = z @ w["ridge"] + w["ridge_bias"]
        logistic = expit(z @ w["logistic"] + w["logistic_bias"])
        z -= w["pls_mean"]
        z /= w["pls_std"]
        pls = z @ w["rotation"]
    compact = np.column_stack([ridge, logistic, pls]).astype(np.float32)
    if compact.shape != (len(esm), 5) or not np.isfinite(compact).all():
        raise ValueError(f"{head} 序列投影异常")
    return compact


def ensemble(tag, x, cfg):
    estimates = []
    for seed in SEEDS:
        model = lgb.Booster(model_file=str(WEIGHTS / f"{tag}_{seed}.txt"))
        if model.feature_name() != cfg["features"] or model.current_iteration() != cfg["rounds"]:
            raise ValueError(f"{tag} 种子 {seed} 的特征顺序或树数量异常")
        estimates.append(model.predict(x, raw_score=True, num_threads=2))
    scores = np.mean(estimates, axis=0)
    if not np.isfinite(scores).all():
        raise ValueError(f"{tag} 预测出现非有限值")
    return scores


def predict(path):
    cfg = check_weights()
    ids, esm, static = read_sites(path, cfg["features"])
    frames = []
    for group, tasks in GROUPS.items():
        shared = ensemble(group, np.column_stack([project(esm, group), static]), cfg)
        raw = {}
        for task in tasks:
            x = np.column_stack([project(esm, task), static])
            for model in MODELS:
                raw[model, task] = ensemble(f"{model}_{task}", x, cfg)
        # 特异项由同一批次全部处理的预测中心化，不使用任何实测响应或检测状态。
        means = {m: np.mean([raw[m, t] for t in tasks], axis=0) for m in MODELS}
        for task in tasks:
            frame = pd.DataFrame({"site_id": ids, "metabolite": task, "batch": group,
                                  "shared_score": shared})
            for model in MODELS:
                residual = raw[model, task] - means[model]
                score = shared + residual
                platt = cfg["platt"][task][model]
                frame[f"residual_{model}"] = residual
                frame[f"score_{model}"] = score
                frame[f"prob_{model}"] = expit(platt["slope"] * score + platt["intercept"])
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="Cysresponse | Decomp & DecompPair")
    parser.add_argument("--input", type=Path, help="位点特征 TSV")
    parser.add_argument("--output", type=Path, help="新的预测 TSV 文件")
    parser.add_argument("--check", action="store_true", help="只核对模型配置与权重 SHA-256")
    args = parser.parse_args()
    if args.check:
        if args.input or args.output:
            parser.error("--check 不与输入输出参数合用")
        check_weights()
        print("OK: 80 LightGBM models, 9 ESM-2 projections, 1 configuration")
        return
    if not args.input or not args.output:
        parser.error("请同时提供 --input 和 --output")
    if args.output.exists():
        raise FileExistsError(args.output)
    results = predict(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, sep="\t", index=False, mode="x")
    print(f"{len(results)} predictions -> {args.output}")


if __name__ == "__main__":
    main()
