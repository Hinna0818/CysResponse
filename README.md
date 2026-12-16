# Cysresponse

用蛋白质序列和半胱氨酸（Cys）周围的结构特征，预测七种代谢物处理后 IA-alkyne 标记信号的变化。每个位点都返回 **Decomp** 和 **DecompPair** 两套预测，供竞争性 ABPP 实验筛选候选位点。

| 训练批次 | 支持的处理 |
|---|---|
| G1 | IDA、I3S |
| G5 | 5HTP、CAA、CDCA、DCA、FA |

仓库包含[原始数据处理流程](docs/preprocessing.md)、[推理入口](predict.py)和[模型权重](weights/)。原始质谱数据、训练与测试表、参考蛋白组、预训练 ESM-2 和 AlphaFold 归档均需在本地另备。使用已有位点特征时，可以直接运行推理。

## 运行推理

从仓库根目录执行。推理依赖按 Python 3.10 环境固定，预处理的额外依赖见[环境说明](docs/preprocessing.md#运行环境)。

```sh
python -m pip install -r requirements.txt
python predict.py --check
python predict.py --input work/sites.tsv --output work/predictions.tsv
```

`--check` 无需实验数据，核对模型配置和 90 个文件的 SHA-256。推理时会再次校验。输出文件必须使用新路径。

### 准备输入

`work/sites.tsv` 使用制表符分隔，每个位点一行，需要以下列。

| 列 | 含义 |
|---|---|
| `site_id` | 唯一位点标识，约定为 UniProt 序列编号、`_C` 和从 1 起算的 Cys 位置 |
| `esm2_000` 至 `esm2_319` | ESM-2 8M 第六层中心 Cys 的 320 个有限数值，窗口左右各最多 15 个残基 |
| [模型配置](weights/model.json) 中 `features` 的最后 20 列 | 窗口性质、pLDDT、UniProt 二硫键标记和局部结构特征。二硫键标记用 0 或 1，缺失结构信息用 NA |

如果已经完成[预处理第 1 至 3 步](docs/preprocessing.md)，可以用下列命令生成输入。第一步使用 Python 3.12 或更高版本和本地 AlphaFold v6 归档，已有 `all_geometry.tsv` 时可跳过。第二步依赖 pandas 和 PyArrow，按 `site_id` 对齐表格。需要指定子集时，添加 `--sites work/selected.tsv`，其中 `site_id` 列须唯一。

```sh
python train/sites_pred/new_src/build_site_geometry.py
python data_preprocess/src/prepare_model_input.py \
  --features data_preprocess/cys_embedding/cys_features.parquet \
  --geometry data_preprocess/cys_embedding/all_geometry.tsv \
  --output work/sites.tsv
```

## 解读预测

每个位点有七行输出。用 `site_id` 和 `metabolite` 确定一行，`batch` 标出训练批次。按同一处理的 `score_Decomp_ens5` 或 `score_DecompPair_ens5` 降序排列，分数越高，预期标记信号下降越强。

| 字段 | 说明 |
|---|---|
| `shared_score` | 该位点在同一批次内的共享响应 |
| `residual_*` | 处理特异响应，已减去同批全部处理的平均预测 |
| `score_*` | 共享响应与特异响应之和，方向对应 −log₂FC |
| `prob_*` | 以训练集折外分数做 Platt 校准，目标为 log₂FC < −1 |

**Decomp** 分别学习共享项和特异项。**DecompPair** 在特异项训练中加入同位点的配对排序损失，比较同一批次内不同处理的响应。两个批次各有一个共享预测头，两套模型共用这两个头。每种处理另有两套特异预测头。每个头对 5 个随机种子的 LightGBM 预测取平均，共 80 个模型。

九组序列投影参数保存在纯数值 NPZ 中。每组将 320 维输入转换为 Ridge 预测、Logistic 概率和 PLS 的第 2 至 4 个分量，再拼接 20 个静态特征。pLDDT 低于 50 或缺失时，模型将 15 个局部结构特征设为缺失。输入无需提供任何处理后的实测信号。

## 适用范围

模型用于上述七种处理下的候选排序。以两组正强度的平均 log₂ 值之差定义 log₂FC。缺失测量不能当作阴性。对从未测量的位点，校准概率仍需独立验证。IA-alkyne 标记下降可以反映竞争或可及性变化，单凭预测不能确认代谢物与 Cys 形成了直接共价加合物。
