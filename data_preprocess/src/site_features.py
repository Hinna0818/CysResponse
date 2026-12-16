import hashlib
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from train.sites_pred.new_src.build_ida_pocket_features import compute_structure_pocket
from .build_cys_embedding import sequence_features
from .build_cys_structure import FIELDS, annotate_entries, compute_model, select_structures
from .cys_hbond_features import CysHbondCalculator, _mapped_model
from .prepare_model_input import STATIC, by_site, model_input
from .site_references import (
    ESM_DIR, download_encoder, http_session, local_models, local_sequences, online_models,
    online_sequences,
)


SITE = re.compile(r"((?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})"
                  r"(?:-[1-9][0-9]*)?)_C([1-9][0-9]*)")
LOCAL_COLUMNS = [name for name in STATIC[5:] if name not in FIELDS]


def read_list(path):
    frame = pd.read_table(path, dtype=str, keep_default_na=False, skip_blank_lines=False)
    if frame.columns.tolist() != ["site_id"] or frame.empty:
        raise ValueError("请提供仅含 site_id 一列且至少有一个位点的 TSV 文件")
    if not isinstance(frame.index, pd.RangeIndex):
        raise ValueError("清单中的列数与表头不符")
    rows = []
    seen = set()
    for line, site in enumerate(frame.site_id, 2):
        match = SITE.fullmatch(site)
        if not match:
            raise ValueError(f"第 {line} 行位点格式错误 {site!r}，示例 P09382_C43")
        if site in seen:
            raise ValueError(f"第 {line} 行重复位点 {site}")
        seen.add(site)
        rows.append((site, match[1], int(match[2])))
    return pd.DataFrame(rows, columns=["site_id", "sequence_id", "cys_position"])


def site_windows(sites, sequences):
    windows = []
    for row in sites.itertuples():
        seq = sequences[row.sequence_id]
        i = row.cys_position - 1
        if i >= len(seq):
            raise ValueError(f"{row.site_id} 超出蛋白长度 {len(seq)}")
        if seq[i] != "C":
            raise ValueError(f"{row.site_id} 在 UniProt 序列中实际为 {seq[i]}，请核对编号和亚型")
        windows.append(seq[max(0, i - 15):i + 16])
    hashes = {acc: hashlib.sha256(seq.encode()).hexdigest() for acc, seq in sequences.items()}
    return sites.assign(window_31=windows, upstream_length=(sites.cys_position - 1).clip(upper=15),
                        sequence_sha256=sites.sequence_id.map(hashes))


def local_geometry(name, compressed, sequence, records, positions):
    mapped = [r for r in records if r["structure_status"] == "mapped"]
    if not mapped:
        return {}
    targets = [(r["site_id"], positions[r["site_id"]], r["af_plddt"]) for r in mapped]
    pocket = compute_structure_pocket((compressed, mapped[0]["structure_sha256"], sequence, targets))
    model, residues, start = _mapped_model(compressed, name, sequence)
    hbond = CysHbondCalculator(model)
    values = {}
    for (site, pos, _), row in zip(targets, pocket, strict=True):
        if site != row["site_id"]:
            raise ValueError(f"口袋特征位点错位 {site}")
        row.update(hbond.calculate(residues[pos - start - 1]))
        # 训练时几何表以 6 位有效数字写出，保持树模型分裂阈值附近的输入一致。
        values[site, name] = [float(f"{row[col]:.6g}") for col in LOCAL_COLUMNS]
    return values


def structure_features(sites, sequences, models):
    positions = sites.set_index("site_id").cys_position.to_dict()
    targets = {acc: [(site, positions[site]) for site in group.site_id]
               for acc, group in sites.groupby("sequence_id")}
    records, geometry = [], {}
    for acc, name, compressed in models:
        rows = compute_model((name, compressed, sequences[acc], targets[acc]))
        records.extend(rows)
        geometry.update(local_geometry(name, compressed, sequences[acc], rows, positions))
    table = select_structures(sites, records)
    # 同一位点可能落在多个片段中，所有结构特征须来自最终选中的同一片段。
    missing = [np.nan] * len(LOCAL_COLUMNS)
    table[LOCAL_COLUMNS] = [geometry[row.site_id, row.structure_model]
                            if row.structure_status == "mapped" else missing
                            for row in table.itertuples()]
    unmapped = table.loc[table.structure_status.ne("mapped"), "site_id"]
    if len(unmapped):
        print(f"{len(unmapped)} 个位点无匹配结构，保留缺失值，前 5 个为 {', '.join(unmapped[:5])}",
              file=sys.stderr)
    return table


def build_features(path, reference_dir=None, cache=Path("work/cache")):
    sites = read_list(path)
    accessions = sites.sequence_id.unique().tolist()
    logging.getLogger("propka").setLevel(logging.ERROR)
    print(f"核对 {len(accessions)} 条 UniProt 序列和 {len(sites)} 个 Cys 位点", flush=True)
    with http_session() as session:
        if reference_dir is None:
            sequences, entries = online_sequences(session, cache, accessions)
        else:
            sequences, entries = local_sequences(reference_dir, accessions)
        sites = site_windows(sites, sequences)
        sites["uniprot_thiol_annotation"] = annotate_entries(sites, entries)
        print("提取 ESM-2 序列特征", flush=True)
        if reference_dir is None:
            encoder = download_encoder(session, cache)
            models = online_models(session, cache, accessions)
        else:
            folder = reference_dir / ".environment_check"
            encoder = folder / ESM_DIR
            models = local_models(folder, sequences)
        encoded = sequence_features(sites, encoder)
        print("计算 AlphaFold v6 结构及局部理化特征", flush=True)
        structure = structure_features(sites, sequences, models)
    table = by_site(encoded).join(by_site(structure.drop(columns="uniprot_thiol_annotation")),
                                  validate="one_to_one")
    return model_input(table)
