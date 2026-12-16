import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent


def main():
    summary = json.loads((ROOT / "extraction_summary.json").read_text(encoding="utf-8"))
    proteins = pd.read_csv(
        ROOT / "protein_sequences.tsv", sep="\t", keep_default_na=False,
        dtype={"sequence_version": str},
    )
    if proteins["sequence_id"].duplicated().any():
        raise ValueError("蛋白质序列表存在重复编号")
    sequence_lookup = proteins.set_index("sequence_id")["sequence"].to_dict()
    expected_counts = {key: sequence.count("C") for key, sequence in sequence_lookup.items()}
    for item in proteins.itertuples(index=False):
        if item.protein_length != len(item.sequence) or item.cys_count != expected_counts[item.sequence_id]:
            raise ValueError(f"蛋白质序列统计不一致：{item.sequence_id}")
        if hashlib.sha256(item.sequence.encode("ascii")).hexdigest() != item.sequence_sha256:
            raise ValueError(f"蛋白质序列哈希不一致：{item.sequence_id}")

    counts = Counter()
    total = 0
    examples = []
    seen_sequences = set()
    active_sequence = None
    previous_position = 0
    # 分块读取真实输出，逐行校验位置、上下游序列和唯一性。
    for chunk in pd.read_csv(
        ROOT / "human_cys_sites.tsv", sep="\t", keep_default_na=False, chunksize=50000
    ):
        for row in chunk.itertuples(index=False):
            sequence = sequence_lookup[row.sequence_id]
            if row.sequence_id != active_sequence:
                if row.sequence_id in seen_sequences:
                    raise ValueError(f"位点记录未按序列分组：{row.sequence_id}")
                seen_sequences.add(row.sequence_id)
                active_sequence = row.sequence_id
                previous_position = 0
            if not previous_position < row.cys_position <= len(sequence):
                raise ValueError(f"位点重复、顺序或坐标错误：{row.site_id}")
            previous_position = row.cys_position
            index = row.cys_position - 1
            if sequence[index] != "C":
                raise ValueError(f"位点对应的氨基酸不是 C：{row.site_id}")
            left = sequence[:index][-15:]
            right = sequence[index + 1:][:15]
            if row.upstream_15 != left or row.downstream_15 != right:
                raise ValueError(f"上下游序列错误：{row.site_id}")
            if row.window_31 != left + "C" + right:
                raise ValueError(f"位点窗口错误：{row.site_id}")
            if (row.upstream_length, row.downstream_length, row.protein_length) != (
                len(left), len(right), len(sequence)
            ):
                raise ValueError(f"长度字段错误：{row.site_id}")
            if row.site_id != f"{row.sequence_id}_C{row.cys_position}":
                raise ValueError(f"位点编号错误：{row.site_id}")
            parts = row.sequence_id.rsplit("-", 1)
            expected_isoform = row.sequence_id if len(parts) == 2 else ""
            if row.isoform_id != expected_isoform or row.protein_id != parts[0]:
                raise ValueError(f"蛋白质或异构体编号错误：{row.site_id}")
            counts[row.sequence_id] += 1
            total += 1
            if row.sequence_id in {"Q86X55", "Q13085"} and len(examples) < 6:
                examples.append(row._asdict())
    if any(counts[key] != value for key, value in expected_counts.items()):
        raise ValueError("输出没有完整覆盖全部输入序列中的 Cys")
    if total != summary["totals"]["cys_sites"]:
        raise ValueError("汇总记录与实际输出行数不一致")
    for filename, expected in summary["outputs"].items():
        with (ROOT / filename).open("rb") as handle:
            observed_hash = hashlib.file_digest(handle, "sha256").hexdigest()
        if observed_hash != expected["sha256"]:
            raise ValueError(f"输出校验和不一致：{filename}")
    result = {
        "passed": True,
        "sequences_checked": len(proteins),
        "site_rows_checked": total,
        "checks": [
            "sequence lengths, Cys counts and SHA256",
            "every Cys position and both flanks against its full sequence",
            "unique site identifiers and per-sequence site counts",
            "isoform-specific coordinates and identifiers",
            "terminal truncation and window lengths",
            "output SHA256 checksums",
        ],
        "real_data_examples": examples,
        "pandas_version": pd.__version__,
    }
    (ROOT / "verification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
