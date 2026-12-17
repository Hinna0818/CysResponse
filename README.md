# CysResponse: Predicting Metabolite-Induced Cysteine Labeling Responses from Competitive ABPP

<div align="center">
  <img src="docs/CysResponse_v1.png" height="350" width="1000" />
</div>

CysResponse 根据人类蛋白质的半胱氨酸（Cys）位点，预测代谢物处理后 IA-alkyne 标记信号下降至少一半（log₂FC ≤ −1）的可能性。**IDA、I3S、5HTP、CAA、CDCA、DCA、FA** 各有一个独立训练的 CorePlus25 双分支模型。

输入一份 Cys 清单即可。程序从 [UniProt](https://www.uniprot.org/) 读取序列并核对位点，用 [ESM-2 8M](https://huggingface.co/biohub/esm2_t6_8M_UR50D) 编码 Cys 周围的序列，从 [AlphaFold DB](https://alphafold.ebi.ac.uk/) 获取 v6 结构并计算局部理化特征，最后调用七个模型预测。无需原始质谱数据或实验标签。

## 安装

使用 Python 3.11。macOS 需要安装 Xcode 命令行工具和 OpenMP（`brew install libomp`），Linux 需具备 C 编译器、Python 开发头文件和 OpenMP 运行库。

```bash
git clone https://github.com/Hinna0818/CysResponse.git
cd CysResponse
python3.11 -m venv work/venv
source work/venv/bin/activate
python -m pip install -r requirements.txt
```

## 输入 Cys 清单

将位点保存为 UTF-8 制表符分隔文件 `my_cys.tsv`，只保留 `site_id` 一列，格式见 [examples/sites.tsv](examples/sites.tsv)。

```tsv
site_id
P09382_C43
P09382_C3
```

每行一个位点，格式为 UniProt 序列编号、`_C` 和从 1 开始的残基位置。例如 `P09382_C43` 表示 P09382 的第 43 个残基是 Cys。使用亚型时保留编号后缀，按该亚型的完整序列计数。重复位点、坐标越界或目标残基不是 Cys 时，程序会停止并指出问题。

## 运行预测

在仓库根目录运行以下命令，默认预测全部七种代谢物。首次试用可将 `my_cys.tsv` 换成 `examples/sites.tsv`。

```bash
python predict.py --sites my_cys.tsv --output predictions.tsv
```

只预测 IDA 时，指定 `--metabolite`。每次运行请使用新的输出文件名。

```bash
python predict.py --sites my_cys.tsv --metabolite IDA --output ida.tsv
```

默认按蛋白编号向 UniProt 和 AlphaFold DB 查询，首次运行还会从 Hugging Face 下载固定版本的 ESM-2。位点坐标和预测结果保留在本机。参考数据缓存在 `work/cache/`，可用 `--cache-dir` 指定其他目录。在线序列与注释可能随数据库更新而变化。网络或下载错误会中止预测。

如已备好[本地参考数据](docs/preprocessing.md#3-序列与结构特征)，可加 `--reference-dir /path/to/project` 离线运行。该目录须包含 `uniprot_data/protein_sequences.tsv`，以及 `.environment_check/` 下的 UniProt 注释、ESM-2 和人类 AlphaFold v6 归档。

## 查看结果

输出为 TSV，每个「位点 × 代谢物」组合占一行。示例中的两个位点默认得到 14 行预测。筛选候选时，先按 `metabolite` 分组，再按 `score_Consensus2_ens5` 从高到低排序。

| 列名 | 含义 |
| --- | --- |
| `site_id` | 输入的 Cys 位点 |
| `metabolite` | 代谢物编号 |
| `score_Consensus2_ens5` | 排序分数，越高越优先验证 |
| `prob_Consensus2_ens5` | 用训练集折外预测校准的 log₂FC ≤ −1 概率 |

缺少匹配结构或位点 pLDDT 低于 50 时，模型按训练规则将 15 个局部结构特征视为缺失。对从未测量的位点，概率的准确性仍需独立验证。标记信号降低可能反映竞争或位点可及性变化，单凭预测无法确认直接共价修饰。
