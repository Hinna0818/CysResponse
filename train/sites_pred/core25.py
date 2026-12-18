import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

ESM = [f"esm2_{i:03d}" for i in range(320)]
STATIC = [
    "window_gravy", "window_acidic_fraction", "window_basic_fraction", "af_plddt",
    "uniprot_is_disulfide", "sidechain_rsasa", "sg_other_heavy_count_6a",
    "sg_burial_shell_ratio", "sg_cb_outward_cos_10a", "cys_pka", "min_dist_pos_n_15a",
    "min_dist_acid_o_15a", "hbond_n_donor_sidechain_5a", "hbond_n_acceptor_sidechain_5a",
    "min_dist_other_sg_15a", "pocket_hydrophobic_frac_8a", "pocket_aromatic_frac_8a",
    "min_dist_aromatic_15a", "chi1_sin", "chi1_cos",
]



WEIGHTS = Path(__file__).resolve().parents[2] / "weights"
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
        raise ValueError(f"Unknown metabolite {task}")
    data = (WEIGHTS / f"{task}.npz").read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256[task]:
        raise ValueError(f"{task} weight checksum mismatch")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        w = dict(archive)
    names = w["features"].tolist()
    if (w["metabolite"] != task or w["model"] != MODEL or w["plddt_cutoff"] != 50
            or names != COMPACT + STATIC):
        raise ValueError(f"{task} model configuration mismatch")
    return w


def read_sites(source):
    columns = ["site_id", *ESM, *STATIC]
    if isinstance(source, pd.DataFrame):
        df = source[columns]
    else:
        df = pd.read_table(source, usecols=columns, dtype={col: np.float32 for col in ESM})
    if df.empty or df.site_id.isna().any() or not df.site_id.is_unique:
        raise ValueError("Expected a nonempty table with unique site IDs")
    if not np.isfinite(df[ESM].to_numpy()).all() or not df.uniprot_is_disulfide.isin([0, 1]).all():
        raise ValueError("Expected finite ESM-2 values and binary disulfide flags")
    if not df.af_plddt.dropna().between(0, 100).all():
        raise ValueError("Expected pLDDT in [0, 100] or NA")
    static = df[STATIC].to_numpy(dtype=np.float32, copy=True)
    if np.isinf(static).any():
        raise ValueError("Infinite static feature")
    # Mask the 15 local features for missing or low-confidence structures.
    static[~df.af_plddt.ge(50).to_numpy(), 5:] = np.nan
    return df.site_id, df[ESM].to_numpy(dtype=np.float32), static


def project(esm, w):
    # Match the float32 transforms used in training.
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
        raise ValueError(f"{w['metabolite']} invalid sequence projection")
    return compact


def ensemble(x, w):
    # Load LightGBM after PyTorch encoding to avoid OpenMP conflicts on macOS.
    import lightgbm as lgb

    score = np.zeros(len(x), dtype=np.float64)
    for branch in BRANCHES:
        weight, mu, sd, _ = w[branch]
        estimates = []
        for seed in w["seeds"]:
            native = w[f"{branch}_{seed}"].tobytes().decode("utf-8")
            model = lgb.Booster(model_str=native)
            estimates.append(model.predict(x, num_threads=2).astype(np.float32))
        # Average seeds before applying out-of-fold normalization.
        avg = np.mean(estimates, axis=0).astype(np.float64)
        score += weight * (avg - mu) / (sd + w["epsilon"])
    if not np.isfinite(score).all():
        raise ValueError(f"{w['metabolite']} nonfinite prediction")
    return score


def predict(path, metabolite=None):
    tasks = [metabolite] if metabolite is not None else list(SHA256)
    ids, esm, static = read_sites(path)
    frames = []
    for task in tasks:
        w = load_weights(task)
        x = np.column_stack([project(esm, w), static])
        score = ensemble(x, w)
        frames.append(pd.DataFrame({
            "site_id": ids, "metabolite": task, f"score_{MODEL}": score,
            f"prob_{MODEL}": expit(w["slope"] * score + w["intercept"]),
        }))
    return pd.concat(frames, ignore_index=True)
