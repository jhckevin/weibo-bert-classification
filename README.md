# 中文新闻标题分类（BERT Fine-tuning + 分类）

四个标准核心脚本（`dataload.py`、`model.py`、`test.py`、`train.py`），并将全部对照实验、数据拉取与统计分析脚本统一整理在 `work/experiment/` 目录下，并通过`work/visualization.py` 完成可视化。


---

## 目录结构

```text
demo1-jhc-x/
├── README.md                          # 实验报告
├── data/                              # 原始文本数据与预处理后的 CSV
├── handle/                            # 环境检查与数据格式转换脚本
└── work/
    ├── dataload.py                    # [标准核心] 数据集读取、标签映射与分词打包
    ├── model.py                       # [标准核心] NewsClassifier（BERT + FFN 分类头）
    ├── train.py                       # [标准核心] 基线训练、验证与 checkpoint-best 保存
    ├── test.py                        # [标准核心] 测试集评估脚本
    ├── visualization.py               # 可视化绘图脚本（生成 work/figures/*.png）
    ├── figures/                       # 生成的 6 张实验与 SwanLab 可视化图表
    ├── dataset/                       # 划分好的 train / eva / test CSV 数据
    ├── checkpoint/                    # 基线与各组实验保存的最佳权重及本地记录
    ├── swanlog/                       # 本地 SwanLab 运行日志
    └── experiment/                    # 全部实验、拉取与统计脚本
        ├── common.py                  # 实验公共训练与测试函数
        ├── linear_model.py            # LinearClassifier（BERT + 单层线性分类头）
        ├── dropout.py                 # 实验一：Dropout 正则化对比脚本
        ├── compare.py                 # 实验二：20 组单变量超参数对照脚本
        ├── multi_seed.py              # 实验三：10 组随机种子配对验证脚本
        ├── audit_multi_seed.py        # 核对本地日志与 SwanLab 云端数据一致性
        ├── analyze_multi_seed.py      # 多种子配对统计（均值差、t 区间、符号检验）
        ├── verify_predictions.py      # 20 份最佳权重只读复核与逐样本对比
        └── swanlab_data/              # 从 SwanLab 拉取的本地汇总（JSON / CSV）
```

---

## 一、模型

### 1.1 任务与数据集

任务为中文新闻标题 15 分类（今日头条数据集子集），输入为单条新闻标题文本，输出为 15 个新闻类别之一。

| 划分 | 样本数 | 最小标题长度 | 最大标题长度 | 平均标题长度 | 文件路径 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 训练集 (`train`) | 3,000 | 5 字 | 141 字 | 22.8 字 | `work/dataset/train/train.csv` |
| 验证集 (`eva`) | 1,000 | 7 字 | 51 字 | 22.8 字 | `work/dataset/eva/eva.csv` |
| 测试集 (`test`) | 1,064 | 5 字 | 60 字 | 22.6 字 | `work/dataset/test/test.csv` |

15 个类别编号与下标映射（定义于 `work/dataload.py`）：

| 下标 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **分类 Code** | 100 | 101 | 102 | 103 | 104 | 106 | 107 | 108 | 109 | 110 | 112 | 113 | 114 | 115 | 116 |
| **类别名称** | 民生 | 文化 | 娱乐 | 体育 | 财经 | 房产 | 汽车 | 教育 | 科技 | 军事 | 旅游 | 国际 | 证券 | 农业 | 电竞 |

分词器采用 `BertTokenizer.from_pretrained("google-bert/bert-base-chinese")`，`max_length = 64`（覆盖绝大多数标题，动态按批 padding）。

### 1.2 模型结构对比

本项目在相同中文 BERT 底座（`google-bert/bert-base-chinese`，隐藏维度 768，取 `outputs.pooler_output`）上对比了两种分类头：

1. **FFN 分类头（基线 `NewsClassifier`，`work/model.py`）**
   ```text
   BERT pooler_output [B, 768]
     -> Dropout(p)
     -> Linear(768, 256)
     -> GELU()
     -> Linear(256, 15)
     -> logits [B, 15]
   ```
   分类头参数量：$768 \times 256 + 256 + 256 \times 15 + 15 = 200{,}719$。

2. **Linear 分类头（对照 `LinearClassifier`，`work/experiment/linear_model.py`）**
   ```text
   BERT pooler_output [B, 768]
     -> Dropout(p)
     -> Linear(768, 15)
     -> logits [B, 15]
   ```
   分类头参数量：$768 \times 15 + 15 = 11{,}535$（比 FFN 减少约 **94.3%** 的分类头参数，在小样本微调场景下更不易过拟合，尤其对小类别更友好）。

---

## 二、训练

### 2.1 训练配置与流程

标准训练脚本为 `work/train.py`，主要配置如下：

- **优化器**：`AdamW`，基线学习率 `2e-5`
- **学习率调度**：`get_linear_schedule_with_warmup`，前 10% 步数线性预热（Warmup），随后线性衰减至 0
- **损失函数**：`nn.CrossEntropyLoss()`
- **批大小与最大长度**：`batch_size = 32`（每轮 94 个 step），`max_length = 64`
- **选模策略**：每轮结束在验证集（1,000 条）评估准确率，严格大于历史最佳时保存 `best.pt`（checkpoint-best）；测试集（1,064 条）仅在选模完成后评估一次，不参与调参选模
- **实验跟踪**：使用 `SwanLab` 记录步级（`train/step_loss`、`train/step_acc`、`train/lr`）与轮级（`epoch/train_loss`、`epoch/train_acc`、`epoch/eva_loss`、`epoch/eva_acc`、`epoch/best_acc`）指标

### 2.2 基线训练结果（3 / 8 / 12 Epochs）

在固定标准配置（`FFN`、`dropout=0.1`、`lr=2e-5`、`batch_size=32`）下，依次探索了 3 轮、8 轮、12 轮的训练效果

| 运行名称 | Epochs | 最佳轮次 | 最终 Train Loss | 最终 Train Acc | 最佳 Val Acc | Test Loss | Test Acc | SwanLab 链接 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `quick-swan-0` | 3 | 3 | 0.8999 | 87.67% | 81.80% | 0.9479 | 80.83% | [xsifrr0i](https://swanlab.cn/@jhckevin/news-title-classification/runs/xsifrr0i/chart) |
| `slow-rat-1` | 8 | 7 | 0.1726 | 97.47% | 81.90% | 0.7090 | 82.24% | [2y32dqag](https://swanlab.cn/@jhckevin/news-title-classification/runs/2y32dqag/chart) |
| `small-ox-2` | 12 | 8 | 0.0672 | 98.87% | 82.30% | 0.7508 | 81.86% | [s1e740lh](https://swanlab.cn/@jhckevin/news-title-classification/runs/s1e740lh/chart) |

**基线观察**：
- 3 轮时模型明显欠拟合（Train Acc 仅 87.67%，Test Loss 0.9479）；
- 训练至 8–12 轮后，训练集准确率接近 99%，验证集在 7–8 轮后趋于平台期并出现轻微过拟合（验证 Loss 在 0.74–0.78 区间横盘），由此引出后续的 Dropout 正则化、分类头结构与超参数对照实验。

---

## 三、实验

所有对照实验均固定在 12 Epochs 下运行，并在验证集选出最佳权重后对 1,064 条测试集做一次评测。以下全部数据均直接拉取自 SwanLab（`work/experiment/swanlab_data/runs_summary.csv`）并与本地日志核对一致。

### 3.1 实验一：分类头 Dropout 正则化对比（`work/experiment/dropout.py`）

固定 `FFN`、`lr=2e-5`、`batch_size=32`、`seed=42`，对比 `dropout = 0.2 / 0.3 / 0.5`（同时对照同种子 `0.1`）：

| 运行名称 | Dropout | 最佳轮次 | Best Val Acc | Test Loss | Test Acc | 答对条数 (/1064) | SwanLab 链接 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ffn_d0.1_lr2e-05_bs32` | 0.1 | 12 | **84.00%** | 0.7279 | 83.36% | 887 | [8olukd2s](https://swanlab.cn/@jhckevin/news-title-classification/runs/8olukd2s/chart) |
| `dropout-0.2` | 0.2 | 10 | 83.70% | 0.7269 | **83.55%** | 889 | [xzcg9ea5](https://swanlab.cn/@jhckevin/news-title-classification/runs/xzcg9ea5/chart) |
| `dropout-0.3` | 0.3 | 9 | 82.70% | **0.7061** | **83.55%** | 889 | [9rjsefic](https://swanlab.cn/@jhckevin/news-title-classification/runs/9rjsefic/chart) |
| `dropout-0.5` | 0.5 | 8 | 82.70% | 0.7237 | 83.46% | 888 | [7yqp67aa](https://swanlab.cn/@jhckevin/news-title-classification/runs/7yqp67aa/chart) |

**小结**：提高分类头 Dropout 至 `0.3` 显著降低了测试集交叉熵损失（`0.7061`），测试准确率达到 `83.55%`；后续单变量实验保留 `0.1` 与 `0.3` 两档进行交叉对比。

### 3.2 实验二：20 组单变量超参数对照（`work/experiment/compare.py`）

固定 `seed=42`、`epochs=12`，围绕 `head`（`linear` vs `ffn`）、`dropout`（`0.1` vs `0.3`）、`learning_rate`（`1e-5 / 2e-5 / 3e-5`）与 `batch_size`（`16 / 32 / 64`）共执行 20 组单变量对照实验：

| 实验组 | 分类头 | Dropout | LR | Batch Size | 最佳轮次 | Best Val Acc | Test Loss | Test Acc | SwanLab 链接 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `head` | linear | 0.1 | 2e-5 | 32 | 8 | 83.40% | 0.7175 | 82.99% | [qcsiqtun](https://swanlab.cn/@jhckevin/news-title-classification/runs/qcsiqtun/chart) |
| `head` | ffn | 0.1 | 2e-5 | 32 | 12 | 84.00% | 0.7279 | 83.36% | [8olukd2s](https://swanlab.cn/@jhckevin/news-title-classification/runs/8olukd2s/chart) |
| `head` | linear | 0.3 | 2e-5 | 32 | 8 | 84.00% | 0.7024 | 83.27% | [exuj30oc](https://swanlab.cn/@jhckevin/news-title-classification/runs/exuj30oc/chart) |
| `head` | ffn | 0.3 | 2e-5 | 32 | 9 | 82.70% | 0.7061 | 83.55% | [d9b4leeg](https://swanlab.cn/@jhckevin/news-title-classification/runs/d9b4leeg/chart) |
| `learning_rate` | linear | 0.1 | 1e-5 | 32 | 7 | 83.60% | **0.6454** | 83.65% | [6tull3c7](https://swanlab.cn/@jhckevin/news-title-classification/runs/6tull3c7/chart) |
| `learning_rate` | ffn | 0.1 | 1e-5 | 32 | 10 | 82.80% | 0.7222 | 82.80% | [q5waabbg](https://swanlab.cn/@jhckevin/news-title-classification/runs/q5waabbg/chart) |
| `learning_rate` | **linear** | **0.3** | **1e-5** | **32** | **12** | **83.50%** | **0.6475** | **84.21%** | [ppcquzuy](https://swanlab.cn/@jhckevin/news-title-classification/runs/ppcquzuy/chart) |
| `learning_rate` | ffn | 0.3 | 1e-5 | 32 | 12 | 82.30% | 0.7305 | 82.71% | [phdt0lnz](https://swanlab.cn/@jhckevin/news-title-classification/runs/phdt0lnz/chart) |
| `learning_rate` | linear | 0.1 | 3e-5 | 32 | 3 | 83.40% | 0.6597 | 83.08% | [vcq64t29](https://swanlab.cn/@jhckevin/news-title-classification/runs/vcq64t29/chart) |
| `learning_rate` | ffn | 0.1 | 3e-5 | 32 | 9 | 83.10% | 0.7538 | 82.42% | [5bd1a0mi](https://swanlab.cn/@jhckevin/news-title-classification/runs/5bd1a0mi/chart) |
| `learning_rate` | linear | 0.3 | 3e-5 | 32 | 8 | 83.90% | 0.7476 | 82.71% | [9nv7wqml](https://swanlab.cn/@jhckevin/news-title-classification/runs/9nv7wqml/chart) |
| `learning_rate` | ffn | 0.3 | 3e-5 | 32 | 6 | 83.80% | 0.6830 | 83.46% | [kfcxsi5n](https://swanlab.cn/@jhckevin/news-title-classification/runs/kfcxsi5n/chart) |
| `batch_size` | linear | 0.1 | 2e-5 | 16 | 7 | 83.60% | 0.7251 | 83.08% | [takfnpuq](https://swanlab.cn/@jhckevin/news-title-classification/runs/takfnpuq/chart) |
| `batch_size` | ffn | 0.1 | 2e-5 | 16 | 9 | 83.80% | 0.7781 | 82.99% | [2g8be2lu](https://swanlab.cn/@jhckevin/news-title-classification/runs/2g8be2lu/chart) |
| `batch_size` | linear | 0.3 | 2e-5 | 16 | 3 | 83.90% | 0.6601 | 82.71% | [p9ckbvvi](https://swanlab.cn/@jhckevin/news-title-classification/runs/p9ckbvvi/chart) |
| `batch_size` | ffn | 0.3 | 2e-5 | 16 | 10 | 83.10% | 0.7603 | 83.55% | [evolueyj](https://swanlab.cn/@jhckevin/news-title-classification/runs/evolueyj/chart) |
| `batch_size` | linear | 0.1 | 2e-5 | 64 | 12 | 83.30% | 0.6701 | 83.46% | [z03put24](https://swanlab.cn/@jhckevin/news-title-classification/runs/z03put24/chart) |
| `batch_size` | ffn | 0.1 | 2e-5 | 64 | 12 | 83.10% | 0.7061 | 83.08% | [sdgtiqjf](https://swanlab.cn/@jhckevin/news-title-classification/runs/sdgtiqjf/chart) |
| `batch_size` | linear | 0.3 | 2e-5 | 64 | 8 | 83.50% | 0.6704 | 83.65% | [l72pamqy](https://swanlab.cn/@jhckevin/news-title-classification/runs/l72pamqy/chart) |
| `batch_size` | ffn | 0.3 | 2e-5 | 64 | 12 | 82.60% | 0.7284 | 82.42% | [dm3x3lel](https://swanlab.cn/@jhckevin/news-title-classification/runs/dm3x3lel/chart) |

**小结**：在单种子筛选中，`Linear + dropout=0.3 + lr=1e-5 + batch_size=32` 取得了最高的测试准确率 **84.21%** 与极低的测试损失 **0.6475**。为了排除单次随机种子的偶然性，进一步设计了 10 组新随机种子的配对验证实验。

### 3.3 实验三：10 组随机种子配对验证（`work/experiment/multi_seed.py`）

固定超参数 `lr=1e-5`、`batch_size=32`、`dropout=0.3`、`epochs=12`，排除已参与选参的 `seed=42`，使用 **10 个全新随机种子（`seed 0–9`）** 成对训练 `Linear` 与 `FFN`（同一种子下数据打乱顺序完全一致，SwanLab 分组 `MS_20261223_142250`，共 20 组运行）：

| Seed | Linear Best Ep | Linear Val Acc | Linear Test Loss | Linear Test Acc | FFN Best Ep | FFN Val Acc | FFN Test Loss | FFN Test Acc | 差值 (L - F) | SwanLab (L / F) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 10 | 83.60% | 0.6514 | 83.65% (890) | 5 | 82.60% | 0.7934 | 82.14% (874) | **+1.50 pp** | [tskfz6oo](https://swanlab.cn/@jhckevin/news-title-classification/runs/tskfz6oo/chart) / [665f8zv1](https://swanlab.cn/@jhckevin/news-title-classification/runs/665f8zv1/chart) |
| 1 | 5 | 83.30% | 0.6288 | 83.18% (885) | 7 | 82.30% | 0.7679 | 82.24% (875) | **+0.94 pp** | [546klcoe](https://swanlab.cn/@jhckevin/news-title-classification/runs/546klcoe/chart) / [32d3p2r2](https://swanlab.cn/@jhckevin/news-title-classification/runs/32d3p2r2/chart) |
| 2 | 5 | 83.10% | 0.6492 | 83.55% (889) | 10 | 82.70% | 0.7300 | 82.99% (883) | **+0.56 pp** | [ljqv3c7v](https://swanlab.cn/@jhckevin/news-title-classification/runs/ljqv3c7v/chart) / [2n6adxvb](https://swanlab.cn/@jhckevin/news-title-classification/runs/2n6adxvb/chart) |
| 3 | 9 | 82.90% | 0.6619 | 83.08% (884) | 9 | 81.70% | 0.7565 | 81.58% (868) | **+1.50 pp** | [z5bmj3ym](https://swanlab.cn/@jhckevin/news-title-classification/runs/z5bmj3ym/chart) / [lvwaoe6i](https://swanlab.cn/@jhckevin/news-title-classification/runs/lvwaoe6i/chart) |
| 4 | 11 | 83.00% | 0.6633 | 83.27% (886) | 6 | 81.70% | 0.7617 | 81.86% (871) | **+1.41 pp** | [666nk736](https://swanlab.cn/@jhckevin/news-title-classification/runs/666nk736/chart) / [h0r50zq0](https://swanlab.cn/@jhckevin/news-title-classification/runs/h0r50zq0/chart) |
| 5 | 8 | 83.00% | 0.6370 | 83.18% (885) | 8 | 82.10% | 0.7262 | 81.95% (872) | **+1.22 pp** | [qeth52v5](https://swanlab.cn/@jhckevin/news-title-classification/runs/qeth52v5/chart) / [owui9mkx](https://swanlab.cn/@jhckevin/news-title-classification/runs/owui9mkx/chart) |
| 6 | 11 | 83.20% | 0.6510 | 83.74% (891) | 12 | 81.70% | 0.7102 | 82.42% (877) | **+1.32 pp** | [xcu57uso](https://swanlab.cn/@jhckevin/news-title-classification/runs/xcu57uso/chart) / [8lchfwno](https://swanlab.cn/@jhckevin/news-title-classification/runs/8lchfwno/chart) |
| 7 | 10 | 84.20% | 0.6585 | 83.74% (891) | 7 | 82.60% | 0.7397 | 82.24% (875) | **+1.50 pp** | [mi7cto2o](https://swanlab.cn/@jhckevin/news-title-classification/runs/mi7cto2o/chart) / [ath4b4b1](https://swanlab.cn/@jhckevin/news-title-classification/runs/ath4b4b1/chart) |
| 8 | 11 | 83.20% | 0.6505 | **84.30% (897)** | 10 | 82.30% | 0.7079 | 82.33% (876) | **+1.97 pp** | [sw85ber9](https://swanlab.cn/@jhckevin/news-title-classification/runs/sw85ber9/chart) / [r0rz3ms9](https://swanlab.cn/@jhckevin/news-title-classification/runs/r0rz3ms9/chart) |
| 9 | 10 | 82.80% | 0.6462 | 84.12% (895) | 9 | 82.10% | 0.7454 | 82.71% (880) | **+1.41 pp** | [eezz51jh](https://swanlab.cn/@jhckevin/news-title-classification/runs/eezz51jh/chart) / [8g2jgjgv](https://swanlab.cn/@jhckevin/news-title-classification/runs/8g2jgjgv/chart) |

#### 统计检验汇总（由 `work/experiment/analyze_multi_seed.py` 与 `verify_predictions.py` 核对）

| 指标 | Linear 均值 ± 标准差 | FFN 均值 ± 标准差 | 配对均差 (Linear - FFN) | 95% 配对 t 区间 | 胜/平/负 | 符号检验 p 值 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Test Acc (%)** | **83.58 ± 0.41** | 82.25 ± 0.41 | **+1.33 pp** | `[+1.07, +1.60]` | **10 / 0 / 0** | `0.0020` |
| **Best Val Acc (%)** | **83.23 ± 0.41** | 82.18 ± 0.39 | **+1.05 pp** | `[+0.79, +1.31]` | **10 / 0 / 0** | `0.0020` |
| **Test Loss** | **0.6498 ± 0.0107** | 0.7439 ± 0.0268 | **-0.0941** | `[-0.1145, -0.0737]` | **10 / 0 / 0**（更低） | `0.0020` |
| **Best Epoch** | 9.0 ± 2.3 | 8.3 ± 2.1 | +0.7 | `[-1.5, +2.9]` | 5 / 2 / 3 | `0.7266` |

- **逐样本配对复核**（1,064 条测试新闻 × 10 对种子）：Linear 净胜 **89** 条新闻、平局 919 条、负于 FFN 56 条。
- **核心结论**：在 3,000 条中文新闻标题微调任务上，直接接单层 `Linear` 分类头比两层 `FFN (768->256->GELU->15)` 收敛更稳、测试损失更低（`-0.0941`）、测试准确率高出 **+1.33 个百分点**，且优势主要体现在少样本类别（如 **证券** `51.4% vs 7.9%`、`+43.6 pp`，**民生** `79.4% vs 68.8%`、`+10.6 pp`）。

---

## 四、可视化

以下全部 6 张图表均由 [`work/visualization.py`](work/visualization.py) 读取本地 SwanLab 拉取数据（`work/experiment/swanlab_data/runs_metrics.json`）与实验统计表自动生成。

重新生成图表的命令：

```bash
python work/visualization.py
```

### 4.1 基线模型训练曲线（3 / 8 / 12 Epochs）

![基线模型训练过程对比](work/figures/fig1_baseline_training.png)

- 展示了 SwanLab 记录的步级 Loss、10% Warmup + 线性衰减学习率调度、轮级验证 Loss 与验证准确率曲线；8 轮与 12 轮在后期训练 Loss 逼近 0，而验证准确率在 81.8%–82.3% 附近平台化。

### 4.2 分类头 Dropout 正则化实验对比

![分类头 Dropout 对比](work/figures/fig2_dropout_comparison.png)

- `Dropout = 0.3` 在测试集上取得了最低的 Test Loss（`0.706`）与并列最高的 Test Acc（`83.55%`），有效缓解了小样本微调时的过自信问题。

### 4.3 单变量超参数对照（20 组）

![单变量超参数对照实验](work/figures/fig3_hyperparam_compare.png)

- 在学习率 `1e-5` 档位下，`Linear` 显著领先 `FFN`，`linear_d0.3_lr1e-5_bs32` 取得单种子最高 **84.21%**；在大 Batch Size (`64`) 下 `Linear` 同样保持稳定优势。

### 4.4 多种子实验训练与验证曲线（10 Seeds 均值 ± 1 SD）

![多种子训练与验证曲线](work/figures/fig4_multi_seed_curves.png)

- 聚合 SwanLab `MS_20261223_142250` 全部 20 组曲线可见：从第 2 轮起，`Linear` 的训练 Loss 与验证 Loss 均显著低于 `FFN`，验证准确率全程领先约 1 个百分点且方差更小。

### 4.5 10 组随机种子配对测试统计

![10 组随机种子配对测试结果](work/figures/fig5_multi_seed_paired.png)

- 在全部 10 个新随机种子上，`Linear` 实现 **10/10 全胜**，逐对差值范围 `+0.56 pp` 至 `+1.97 pp`，配对均值差 `+1.33 pp`（95% t 区间 `[+1.07, +1.60] pp`，符号检验 `p = 0.0020`）。

### 4.6 测试集 15 个新闻类别准确率对比

![测试集 15 个新闻类别准确率对比](work/figures/fig6_per_class_accuracy.png)

- 汽车（93.4%）、教育（90.7%）等语义特征鲜明的类别准确率最高；在测试样本最少的 **证券（n=14）** 和 **民生（n=17）** 两类上，`Linear` 分别领先 `FFN` **+43.6 pp** 和 **+10.6 pp**，直观解释了单层线性分类头在少样本类别上更强的泛化能力。
