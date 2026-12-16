import argparse
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from data_preprocess.src.prepare_model_input import ESM, STATIC


WEIGHTS = Path(__file__).resolve().parent / "weights"
SHA256 = {
    "IDA": "834288fd0d34588b811bacdb9aa28d26436fad12be959eb525bc8c1d42ec090f",
    "I3S": "c719aca8b11a9dc8c19baa3b75fbab0553dd1c95a92aa1dfbabce3efcf6dad8a",
    "5HTP": "02cb6f88c4951df6b41014e0431f9d7b5c58a2ea98764a52362fdfb9811b6c07",
    "CAA": "aae063c88a372534f1e602496fcacabffffe58a152344284d01bc24498c8e2e0",
    "CDCA": "ceee99d5f3ed94be4528330d07c2b8fe0fa5da1e044dcf6f6ccc81b072037124",
    "DCA": "e02a8f9294807a99636b362e6d3ac6421a4454ce6816258fe336735f99e73885",
    "FA": "e53e5a028436284ca211e3b84c9df02cb8373f1d8a9169fcb69fda86661d7760",
}
BRANCHES = ("L5_ListwiseBCE", "L1_Downside_Huber")
MODEL = "Consensus2_ens5"
COMPACT = ["esm2_ridge_log2fc", "esm2_logreg_down", "esm2_pls1", "esm2_pls2", "esm2_pls3"]


def load_weights(task):
    if task not in SHA256:
        raise ValueError(f"未知代谢物 {task}")
    data = (WEIGHTS / f"{task}.npz").read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256[task]:
        raise ValueError(f"{task} 权重 SHA-256 不匹配")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        w = dict(archive)
    names = w["features"].tolist()
    if (w["metabolite"] != task or w["model"] != MODEL or w["plddt_cutoff"] != 50
            or names != COMPACT + STATIC):
        raise ValueError(f"{task} 模型配置不匹配")
    return w


def read_sites(source, names):
    columns = ["site_id", *ESM, *names[5:]]
    if isinstance(source, pd.DataFrame):
        df = source[columns]
    else:
        df = pd.read_table(source, usecols=columns, dtype={col: np.float32 for col in ESM})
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


def project(esm, w):
    # 与训练时 StandardScaler 和 PLS 的 float32 原位变换保持一致。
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
        raise ValueError(f"{w['metabolite']} 序列投影异常")
    return compact


def ensemble(x, w):
    # macOS 上先载入 LightGBM 的 OpenMP 库会干扰 PyTorch 的多线程序列编码。
    import lightgbm as lgb

    score = np.zeros(len(x), dtype=np.float64)
    for branch in BRANCHES:
        weight, mu, sd, rounds = w[branch]
        estimates = []
        for seed in w["seeds"]:
            native = w[f"{branch}_{seed}"].tobytes().decode("utf-8")
            model = lgb.Booster(model_str=native)
            if model.feature_name() != w["features"].tolist() or model.current_iteration() != rounds:
                raise ValueError(f"{branch} 种子 {seed} 的特征顺序或迭代轮数异常")
            estimates.append(model.predict(x, num_threads=2).astype(np.float32))
        # 原训练流程先以 float32 求种子均值，再用训练折外统计量做标准化。
        avg = np.mean(estimates, axis=0).astype(np.float64)
        score += weight * (avg - mu) / (sd + w["epsilon"])
    if not np.isfinite(score).all():
        raise ValueError(f"{w['metabolite']} 预测出现非有限值")
    return score


def predict(path, metabolite=None):
    tasks = [metabolite] if metabolite is not None else list(SHA256)
    names = None
    frames = []
    for task in tasks:
        w = load_weights(task)
        if names is None:
            names = w["features"].tolist()
            ids, esm, static = read_sites(path, names)
        elif names != w["features"].tolist():
            raise ValueError(f"{task} 的输入顺序与其他模型不一致")
        x = np.column_stack([project(esm, w), static])
        score = ensemble(x, w)
        frames.append(pd.DataFrame({
            "site_id": ids, "metabolite": task, f"score_{MODEL}": score,
            f"prob_{MODEL}": expit(w["slope"] * score + w["intercept"]),
        }))
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="Cysresponse | CorePlus25 Consensus2")
    parser.add_argument("--metabolite", choices=list(SHA256), help="只加载指定代谢物的模型")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sites", type=Path, help="含 site_id 列的 Cys 位点清单 TSV")
    source.add_argument("--input", type=Path, help="已有的完整位点特征 TSV")
    source.add_argument("--check", action="store_true", help="只核对模型配置与权重 SHA-256")
    refs = parser.add_mutually_exclusive_group()
    refs.add_argument("--reference-dir", type=Path, help="从本地项目参考库离线计算特征")
    refs.add_argument("--cache-dir", type=Path, help="在线参考数据的缓存目录，默认 work/cache")
    parser.add_argument("--output", type=Path, help="新的预测 TSV 文件")
    args = parser.parse_args()
    if not args.sites and (args.reference_dir or args.cache_dir):
        parser.error("--reference-dir 和 --cache-dir 仅适用于 --sites")
    if args.check:
        if args.output:
            parser.error("--check 不与 --output 合用")
        for task in ([args.metabolite] if args.metabolite else SHA256):
            load_weights(task)
            print(f"OK {task}.npz")
        return
    if not args.output:
        parser.error("请提供 --output")
    if args.output.exists():
        parser.error(f"输出文件已存在，请换用新路径 {args.output}")
    data = args.input
    if args.sites:
        from data_preprocess.src.site_features import build_features

        try:
            data = build_features(args.sites, args.reference_dir, args.cache_dir or Path("work/cache"))
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    results = predict(data, args.metabolite)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, sep="\t", index=False, mode="x")
    print(f"{len(results)} predictions -> {args.output}")


if __name__ == "__main__":
    main()
