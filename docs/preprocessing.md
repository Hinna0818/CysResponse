# 从 DIA-NN 到 Cys 位点特征

所有命令从仓库根目录执行。流程沿用原实验的五批设计和探针标记质量。原始文件、各针强度、标签、参考序列与结构归档均由使用者在本地准备。请使用独立工作副本，部分步骤会更新同名输出。

## 运行环境

| 步骤 | 依赖 |
|---|---|
| 序列、质谱与分组 | Python 3.11 或更高版本，NumPy、pandas、Biopython、lxml、pyahocorasick |
| 差异分析 | R、Bioconductor limma |
| ESM-2 与结构 | PyTorch、Transformers、safetensors、PyArrow、requests、urllib3、FreeSASA、PROPKA、SciPy |
| 同源划分与局部结构 | MMseqs2、SciPy、Biopython、PyArrow、Biotite。局部结构脚本使用 Python 3.12 或更高版本的 `itertools.batched` |

## 1. 参考序列和位点强度

将 UniProt 人类参考蛋白组 UP000005640 同一版本的 `RELEASE.metalink`、`UP000005640_9606.fasta.gz` 和 `UP000005640_9606_additional.fasta.gz` 放入 `uniprot_data/`。原流程使用 2026_04。提取脚本按清单检查 FASTA 的大小和 MD5，保留 isoform 编号，并输出 `protein_sequences.tsv` 和 `human_cys_sites.tsv`。位点坐标从 1 开始。

将 DIA-NN 报告放在 `test_data/report.tsv`。需要 Run、File.Name、Precursor.Id、Proteotypic、Protein.Ids、Stripped.Sequence、Modified.Sequence、Precursor.Charge、Q.Value、Global.Q.Value、Global.PG.Q.Value、Precursor.Normalised 和 Precursor.Quantity。

```sh
export CTRL_DATE=YYYYMMDD  # 替换为本地 Ctrl 采集日期
python uniprot_data/extract_cys_sites.py
python uniprot_data/verify_cys_sites.py
python data_preprocess/src/build_cys_run_signal.py \
  --report test_data/report.tsv --fasta uniprot_data/UP000005640_9606.fasta.gz \
  --ctrl-date "$CTRL_DATE" --outdir data_preprocess/cys_run_signal
```

脚本要求三项 Q 值均不超过 0.01，筛选带 `C(238.14297)` 标记、仅含一个 Cys 且可唯一定位到主 FASTA 已审阅条目的肽段。每针分别汇总 `Precursor.Normalised`。分组读取未按 Ctrl 筛选的 `site_run_normalised_sum.tsv`，另用 `cys_site_intensity_final_ctrl_<日期>.tsv` 补充基因名。两步使用相同的 `CTRL_DATE`。

## 2. 实验设计和 log₂FC

在 `meta_data/run_experimental_batches.tsv` 中每针写一行。必需列为 `run`、`condition`（Ctrl 或 Exp）、`treatment`（Ctrl 或代谢物）、`repeat_from_run_name`（1、2、3）和 `experimental_batch`（group1 至 group5）。`run` 必须与强度矩阵的列名一一对应。针号本身不能证明生物学独立性。

```sh
python data_preprocess/src/split_direct_ctrl_tables.py --ctrl-date "$CTRL_DATE"
Rscript data_preprocess/src/calculate_direct_log2fc.R
Rscript data_preprocess/src/calculate_bridged_log2fc.R
python data_preprocess/src/calculate_group3_external_log2fc.py
```

核对 `data_preprocess/exp_ctrl_group/log2fc_data/` 顶层共 23 张比较表。保留原始零和 NA，仅正强度参与对数计算。

- group1 和 group5 共 9 个同批比较。两组各至少两针为正时，训练标签为 Exp 与 Ctrl 正强度的平均 log₂ 值之差。其他组合保留检测状态，训练标签留空。
- group2 以 group5 的 5HTP、group4 以 group1 的 IDA 桥接，共 9 个比较。四组各至少两针为正才纳入检验。同批和桥接比较均用 limma，按代谢物分别进行 BH 校正。
- group3 的 5 个处理使用 group1 外部对照，并以 group5 复核。跨批差值只用于描述。

## 3. 序列与结构特征

将 [ESM-2 8M 固定版本](https://huggingface.co/biohub/esm2_t6_8M_UR50D/tree/c731040fcd8d73dceaa04b0a8e6329b345b0f5df) 的模型、配置和分词器文件放入 `.environment_check/esm2_t6_8M_UR50D/`。编码器验证 `model.safetensors` 的 SHA-256，从每侧最多 15 个残基的窗口提取第六层中心 Cys 的 320 维向量。

将 UniProt 人类已审阅条目的 accession、sequence、ft_disulfid 和 ft_binding 以压缩 JSON 格式放入 `.environment_check/human_binding_disulfide.json.gz`。使用与参考序列一致的快照。AlphaFold DB 人类 v6 归档放入 `.environment_check/UP000005640_9606_HUMAN_v6.tar`，缺少归档时可运行 `python data_preprocess/src/fetch_cys_structures.py` 分段下载。下载器固定检查 5,177,506,304 字节，其他版本需另行核对。

```sh
python data_preprocess/src/build_cys_embedding.py
python data_preprocess/src/build_cys_structure.py \
  --archive .environment_check/UP000005640_9606_HUMAN_v6.tar --workers 4
python data_preprocess/src/cys_hbond_features.py --all
python data_preprocess/src/test_cys_hbond_features.py
```

前两步按 23 张表的位点并集生成特征。第三步补充潜在氢键供体和受体的邻域计数，更新 `data_preprocess/cys_embedding/cys_features.parquet`。缺少结构时保留缺失状态。测试使用真实 P04637 坐标，检查残基映射、邻域计数和结构来源。

## 4. 按蛋白同源簇划分

```sh
python train/sites_pred/src/split_sites.py --mmseqs mmseqs
```

该步骤只纳入 9 个同批任务的有效训练标签。MMseqs2 默认要求序列一致性至少 40%、双向覆盖至少 80%，同一蛋白的 isoform 归入同一簇。按簇划分约 20% 测试集和训练集内 5 折，种子为 42。核对 `train/sites_pred/data/audit/manifest.json` 和 `split_summary.tsv` 中的版本、输入散列与划分记录。重新划分须指定空的 `--output-dir`，下游脚本默认使用原输出路径。

单独复核 IDA 局部结构时可运行 `python train/sites_pred/src/build_ida_context.py`，它读取 IDA 训练和测试位点，输出 `train/sites_pred/data/ida_context/site_context.tsv`。全位点几何特征和模型使用见[仓库首页](../README.md)。
