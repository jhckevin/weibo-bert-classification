"""根据 SwanLab 拉取的数据与实验统计结果生成项目可视化图表。"""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

WORK = Path(__file__).resolve().parent
SWANLAB_JSON = WORK / "experiment" / "swanlab_data" / "runs_metrics.json"
RECORDS_DIR = WORK / "checkpoint" / "experiment" / "records"
COMPARE_CSV = RECORDS_DIR / "20261223_040010" / "summary.csv"
DROPOUT_CSV = WORK / "checkpoint" / "experiment" / "dropout" / "20261223_000839" / "summary.csv"
MS_STATS_DIR = RECORDS_DIR / "MS_20261223_1421"
TEST_CSV = WORK / "dataset" / "test" / "test.csv"
FIG_DIR = WORK / "figures"

# 15 个新闻类别的下标与中文名称映射（与 dataload.py 保持一致）
ID_TO_NAME = [
    "民生", "文化", "娱乐", "体育", "财经",
    "房产", "汽车", "教育", "科技", "军事",
    "旅游", "国际", "证券", "农业", "电竞",
]

# 统一配色，清晰易读
COLOR_LINEAR = "#007664"
COLOR_FFN = "#C44E34"
COLOR_BLUE = "#2B6CB0"
COLOR_ORANGE = "#D97706"
COLOR_PURPLE = "#6B46C1"
COLOR_GRAY = "#64748B"


def setup_style():
    """配置中文字体和简洁清爽的绘图风格。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"


def load_swanlab_runs():
    """读取从 SwanLab 拉取到本地的全部运行记录。"""
    data = json.loads(SWANLAB_JSON.read_text(encoding="utf-8"))
    by_name = {item["name"]: item for item in data}
    return data, by_name


def read_csv_rows(path):
    """读取 CSV 表格并返回字典列表。"""
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def get_xy(run, key):
    """取出某条曲线的横纵坐标列表。"""
    points = run["curves"].get(key, [])
    xs = [p["step"] for p in points]
    ys = [p["value"] for p in points]
    return xs, ys


def plot_baseline_training(runs_by_name):
    """图 1：基线模型 3 / 8 / 12 轮训练曲线与测试表现对比（来自 SwanLab）。"""
    baseline_specs = [
        ("quick-swan-0", "3 Epochs (baseline)", COLOR_BLUE, 0.8083),
        ("slow-rat-1", "8 Epochs (baseline)", COLOR_ORANGE, 0.8224),
        ("small-ox-2", "12 Epochs (baseline)", COLOR_LINEAR, 0.8186),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=180)
    fig.suptitle("基线模型（FFN 分类头）训练过程对比（SwanLab 曲线）", fontsize=14, fontweight="bold")

    # 子图 1：步级训练损失
    ax = axes[0, 0]
    for run_name, label, color, _ in baseline_specs:
        xs, ys = get_xy(runs_by_name[run_name], "train/step_loss")
        ax.plot(xs, ys, label=label, color=color, linewidth=1.8)
    ax.set_title("训练步级 Loss（每 10 Step）")
    ax.set_xlabel("Global Step")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.legend()

    # 子图 2：学习率热身与线性衰减
    ax = axes[0, 1]
    for run_name, label, color, _ in baseline_specs:
        xs, ys = get_xy(runs_by_name[run_name], "train/lr")
        ax.plot(xs, [v * 1e5 for v in ys], label=label, color=color, linewidth=1.8)
    ax.set_title("学习率调度（10% Warmup + 线性衰减）")
    ax.set_xlabel("Global Step")
    ax.set_ylabel("Learning Rate (×1e-5)")
    ax.legend()

    # 子图 3：轮级验证损失
    ax = axes[1, 0]
    for run_name, label, color, _ in baseline_specs:
        xs, ys = get_xy(runs_by_name[run_name], "epoch/eva_loss")
        ax.plot(xs, ys, marker="o", markersize=4, label=label, color=color, linewidth=1.8)
    ax.set_title("每轮验证集 Loss（过拟合趋势观察）")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Loss")
    ax.legend()

    # 子图 4：轮级验证准确率 + 测试集准确率标注
    ax = axes[1, 1]
    for run_name, label, color, test_acc in baseline_specs:
        xs, ys = get_xy(runs_by_name[run_name], "epoch/eva_acc")
        ys_pct = [v * 100 for v in ys]
        ax.plot(
            xs, ys_pct, marker="o", markersize=4,
            label=f"{label} | Test {test_acc * 100:.2f}%",
            color=color, linewidth=1.8,
        )
    ax.set_title("每轮验证集准确率（%）")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_ylim(72, 85)
    ax.legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_baseline_training.png", bbox_inches="tight")
    plt.close(fig)


def plot_dropout_comparison(runs_by_name):
    """图 2：FFN 分类头不同 Dropout（0.1 / 0.2 / 0.3 / 0.5）对比。"""
    dropout_runs = [
        ("ffn_d0.1_lr2e-05_bs32", "Dropout 0.1", COLOR_GRAY),
        ("dropout-0.2", "Dropout 0.2", COLOR_BLUE),
        ("dropout-0.3", "Dropout 0.3", COLOR_LINEAR),
        ("dropout-0.5", "Dropout 0.5", COLOR_ORANGE),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180)
    fig.suptitle("分类头 Dropout 正则化实验对比（FFN, lr=2e-5, bs=32, seed=42）", fontsize=13, fontweight="bold")

    # 左图：验证准确率曲线
    ax = axes[0]
    for run_name, label, color in dropout_runs:
        xs, ys = get_xy(runs_by_name[run_name], "epoch/eva_acc")
        ax.plot(xs, [v * 100 for v in ys], marker="o", markersize=4, label=label, color=color, linewidth=1.8)
    ax.set_title("每轮验证准确率曲线（SwanLab）")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_ylim(72, 85.5)
    ax.legend(loc="lower right")

    # 右图：最佳验证准确率 vs 测试准确率柱状图
    ax = axes[1]
    labels = [item[1] for item in dropout_runs]
    val_accs = [runs_by_name[item[0]]["summary"]["best_eva_acc"] * 100 for item in dropout_runs]
    test_accs = [runs_by_name[item[0]]["summary"]["test_acc"] * 100 for item in dropout_runs]
    test_losses = [runs_by_name[item[0]]["summary"]["test_loss"] for item in dropout_runs]

    x = np.arange(len(labels))
    width = 0.34
    bars1 = ax.bar(x - width / 2, val_accs, width, label="Best Val Acc (%)", color=COLOR_BLUE, alpha=0.85)
    bars2 = ax.bar(x + width / 2, test_accs, width, label="Test Acc (%)", color=COLOR_LINEAR, alpha=0.9)

    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5)
    for bar, loss in zip(bars2, test_losses):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, h + 0.12,
            f"{h:.2f}%\n(L={loss:.3f})", ha="center", va="bottom", fontsize=8,
        )

    ax.set_title("验证与测试准确率对比（附 Test Loss）")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(81.5, 85.6)
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_dropout_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_hyperparam_compare():
    """图 3：单变量对照实验（20 组）：分类头 × 学习率 × Batch Size × Dropout。"""
    rows = read_csv_rows(COMPARE_CSV)
    lookup = {}
    for row in rows:
        key = (row["head"], float(row["dropout"]), float(row["lr"]), int(row["batch_size"]))
        lookup[key] = {
            "test_acc": float(row["test_acc"]) * 100.0,
            "test_loss": float(row["test_loss"]),
            "val_acc": float(row["best_eva_acc"]) * 100.0,
        }

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)
    fig.suptitle("单变量超参数对照实验（20 组，seed=42，12 Epochs）", fontsize=13.5, fontweight="bold")

    series_cfg = [
        ("linear", 0.3, "Linear (d=0.3)", COLOR_LINEAR),
        ("linear", 0.1, "Linear (d=0.1)", "#52A899"),
        ("ffn", 0.3, "FFN (d=0.3)", COLOR_FFN),
        ("ffn", 0.1, "FFN (d=0.1)", "#E08B73"),
    ]
    width = 0.19
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]

    # 左图：学习率扫描（固定 bs=32）
    ax = axes[0]
    lrs = [1e-5, 2e-5, 3e-5]
    x = np.arange(len(lrs))
    for (head, dropout, label, color), offset in zip(series_cfg, offsets):
        ys = [lookup[(head, dropout, lr, 32)]["test_acc"] for lr in lrs]
        bars = ax.bar(x + offset, ys, width, label=label, color=color, alpha=0.92)
        for bar, val in zip(bars, ys):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.06, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.annotate(
        "最高 84.21%",
        xy=(0 + offsets[0], 84.21), xytext=(0.12, 84.55),
        arrowprops=dict(arrowstyle="->", color=COLOR_LINEAR, lw=1.2),
        fontsize=8.8, fontweight="bold", color=COLOR_LINEAR,
    )
    ax.set_title("学习率对比（固定 Batch Size = 32）")
    ax.set_xticks(x)
    ax.set_xticklabels(["1e-5", "2e-5", "3e-5"])
    ax.set_xlabel("Learning Rate")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(81.8, 84.9)
    ax.legend(loc="upper right", fontsize=8.5, ncol=2)

    # 右图：Batch Size 扫描（固定 lr=2e-5）
    ax = axes[1]
    bss = [16, 32, 64]
    x = np.arange(len(bss))
    for (head, dropout, label, color), offset in zip(series_cfg, offsets):
        ys = [lookup[(head, dropout, 2e-5, bs)]["test_acc"] for bs in bss]
        bars = ax.bar(x + offset, ys, width, label=label, color=color, alpha=0.92)
        for bar, val in zip(bars, ys):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.06, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_title("Batch Size 对比（固定 Learning Rate = 2e-5）")
    ax.set_xticks(x)
    ax.set_xticklabels(["16", "32", "64"])
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(81.8, 84.9)
    ax.legend(loc="upper right", fontsize=8.5, ncol=2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_hyperparam_compare.png", bbox_inches="tight")
    plt.close(fig)


def plot_multi_seed_curves(all_runs):
    """图 4：10 组随机种子训练/验证曲线汇总（均值 ± 标准差，来自 SwanLab）。"""
    ms_runs = [r for r in all_runs if r["group"] == "MS_20261223_142250"]
    epochs = np.arange(1, 13)

    def collect_matrix(head, metric_key, scale=1.0):
        matrix = []
        for run in ms_runs:
            if run["config"].get("head") != head:
                continue
            _, ys = get_xy(run, metric_key)
            matrix.append([v * scale for v in ys])
        return np.array(matrix)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), dpi=180)
    fig.suptitle("多种子实验（10 Seeds, lr=1e-5, bs=32, d=0.3）训练与验证曲线（均值 ± 1 SD）", fontsize=13, fontweight="bold")

    panels = [
        ("epoch/train_loss", "训练 Loss", "Train Loss", 1.0),
        ("epoch/eva_loss", "验证 Loss（Linear 明显更低）", "Validation Loss", 1.0),
        ("epoch/eva_acc", "验证准确率（%）", "Validation Accuracy (%)", 100.0),
    ]

    for ax, (key, title, ylabel, scale) in zip(axes, panels):
        for head, label, color in [("linear", "Linear (10 seeds)", COLOR_LINEAR), ("ffn", "FFN (10 seeds)", COLOR_FFN)]:
            mat = collect_matrix(head, key, scale)
            mean = mat.mean(axis=0)
            sd = mat.std(axis=0, ddof=1)
            ax.plot(epochs, mean, marker="o", markersize=3.5, label=label, color=color, linewidth=2.0)
            ax.fill_between(epochs, mean - sd, mean + sd, color=color, alpha=0.16)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_xticks(epochs)
        ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_multi_seed_curves.png", bbox_inches="tight")
    plt.close(fig)


def plot_multi_seed_paired():
    """图 5：10 组随机种子配对测试准确率与差值统计图。"""
    pairs = read_csv_rows(MS_STATS_DIR / "pairs.csv")
    stats = json.loads((MS_STATS_DIR / "stats.json").read_text(encoding="utf-8"))

    seeds = [int(r["seed"]) for r in pairs]
    linear_acc = [float(r["linear_test_acc"]) * 100.0 for r in pairs]
    ffn_acc = [float(r["ffn_test_acc"]) * 100.0 for r in pairs]
    diffs = [float(r["linear_minus_ffn_pp"]) for r in pairs]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=180)
    fig.suptitle("10 组随机种子配对测试结果：Linear 10/10 全面胜出", fontsize=13.5, fontweight="bold")

    # 左图：每个种子下的 Linear vs FFN 配对散点折线
    ax = axes[0]
    x = np.arange(len(seeds))
    for xi, yl, yf in zip(x, linear_acc, ffn_acc):
        ax.plot([xi, xi], [yf, yl], color="#94A3B8", linewidth=1.4, zorder=1)
    ax.scatter(x, linear_acc, color=COLOR_LINEAR, s=55, label=f"Linear (均值 {stats['test_acc']['linear_mean']:.2f}% ± {stats['test_acc']['linear_sd']:.2f}%)", zorder=3)
    ax.scatter(x, ffn_acc, color=COLOR_FFN, s=55, marker="s", label=f"FFN (均值 {stats['test_acc']['ffn_mean']:.2f}% ± {stats['test_acc']['ffn_sd']:.2f}%)", zorder=3)
    ax.axhline(stats["test_acc"]["linear_mean"], color=COLOR_LINEAR, linestyle="--", alpha=0.6, linewidth=1.2)
    ax.axhline(stats["test_acc"]["ffn_mean"], color=COLOR_FFN, linestyle="--", alpha=0.6, linewidth=1.2)
    ax.set_title("同一种子下 Linear 与 FFN 测试准确率")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Seed {s}" for s in seeds], rotation=20)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(81.0, 84.8)
    ax.legend(loc="lower right", fontsize=8.8)

    # 右图：逐对差值柱状图（Linear - FFN）
    ax = axes[1]
    mean_diff = stats["test_acc"]["mean_difference"]
    ci_low, ci_high = stats["test_acc"]["ci95"]
    bars = ax.bar(x, diffs, color=COLOR_LINEAR, alpha=0.85, width=0.58)
    ax.axhline(0, color="#334155", linewidth=1.0)
    ax.axhline(mean_diff, color=COLOR_ORANGE, linestyle="-", linewidth=1.8, label=f"配对均差 +{mean_diff:.2f} pp")
    ax.axhspan(ci_low, ci_high, color=COLOR_ORANGE, alpha=0.18, label=f"95% 配对 t 区间 [{ci_low:+.2f}, {ci_high:+.2f}] pp")

    for bar, val in zip(bars, diffs):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.04, f"+{val:.2f}", ha="center", va="bottom", fontsize=8.5)

    ax.set_title(f"逐对差值（Linear - FFN，符号检验 p = {stats['test_acc']['p_sign']:.4f}）")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Seed {s}" for s in seeds], rotation=20)
    ax.set_ylabel("Accuracy Difference (pp)")
    ax.set_ylim(0, 2.35)
    ax.legend(loc="upper left", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_multi_seed_paired.png", bbox_inches="tight")
    plt.close(fig)


def plot_per_class_accuracy():
    """图 6：测试集 15 个类别在 10 组随机种子下的平均准确率对比。"""
    pred_rows = read_csv_rows(MS_STATS_DIR / "predictions.csv")
    labels = np.array([int(r["label"]) for r in pred_rows])

    linear_preds = np.array([[int(r[f"linear_{s}"]) for r in pred_rows] for s in range(10)])
    ffn_preds = np.array([[int(r[f"ffn_{s}"]) for r in pred_rows] for s in range(10)])

    class_stats = []
    for class_id, class_name in enumerate(ID_TO_NAME):
        mask = labels == class_id
        count = int(mask.sum())
        acc_linear = float((linear_preds[:, mask] == class_id).mean() * 100.0)
        acc_ffn = float((ffn_preds[:, mask] == class_id).mean() * 100.0)
        class_stats.append((class_name, count, acc_linear, acc_ffn, acc_linear - acc_ffn))

    # 按 Linear 准确率从低到高排序，方便横向柱状图从高到低展示
    class_stats.sort(key=lambda item: item[2])

    names = [f"{item[0]} (n={item[1]})" for item in class_stats]
    acc_l = [item[2] for item in class_stats]
    acc_f = [item[3] for item in class_stats]

    fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=180)
    y = np.arange(len(names))
    height = 0.36

    ax.barh(y + height / 2, acc_l, height, label="Linear (10 种子均值)", color=COLOR_LINEAR, alpha=0.9)
    ax.barh(y - height / 2, acc_f, height, label="FFN (10 种子均值)", color=COLOR_FFN, alpha=0.82)

    for yi, vl, vf in zip(y, acc_l, acc_f):
        diff = vl - vf
        ax.text(max(vl, vf) + 0.6, yi, f"{vl:.1f}% vs {vf:.1f}% ({diff:+.1f} pp)", va="center", fontsize=8.3, color="#334155")

    ax.set_title("测试集 15 个新闻类别准确率对比（10 组随机种子平均，共 1,064 条）", fontsize=13, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("Category Accuracy (%)")
    ax.set_xlim(0, 122)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_per_class_accuracy.png", bbox_inches="tight")
    plt.close(fig)


def main():
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    all_runs, runs_by_name = load_swanlab_runs()
    print(f"已加载 {len(all_runs)} 条 SwanLab 记录，开始生成图表...")

    plot_baseline_training(runs_by_name)
    plot_dropout_comparison(runs_by_name)
    plot_hyperparam_compare()
    plot_multi_seed_curves(all_runs)
    plot_multi_seed_paired()
    plot_per_class_accuracy()

    print("全部 6 张图表已生成到：", FIG_DIR)


if __name__ == "__main__":
    main()
