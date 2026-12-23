"""对 10 组随机种子的 Linear 与 FFN 结果做配对统计，输出 JSON 和 CSV 汇总表。"""

import csv
import json
import math
import statistics
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent
RECORDS_ROOT = WORK / "checkpoint" / "experiment" / "records"
RUN_DIR = RECORDS_ROOT / "MS_20261223_142250"
OUTPUT_DIR = RECORDS_ROOT / "MS_20261223_1421"

TEST_SIZE = 1064
# 自由度为 9 的双侧 95% t 分布临界值
T_CRIT_DF9 = 2.2621571628540993


def read_csv_rows(path):
    """读取 CSV 文件并返回字典列表。"""
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def compute_paired_stats(linear_values, ffn_values):
    """计算配对均值差、95% t 置信区间和双侧精确符号检验 p 值。"""
    n = len(linear_values)
    diffs = [a - b for a, b in zip(linear_values, ffn_values)]
    mean_diff = statistics.mean(diffs)
    se = statistics.stdev(diffs) / math.sqrt(n)
    half_width = T_CRIT_DF9 * se

    positive = sum(d > 0 for d in diffs)
    negative = sum(d < 0 for d in diffs)
    non_tie = positive + negative
    if non_tie > 0:
        tail = sum(math.comb(non_tie, i) for i in range(min(positive, negative) + 1))
        p_sign = min(1.0, 2.0 * tail / (2 ** non_tie))
    else:
        p_sign = 1.0

    return {
        "linear_mean": statistics.mean(linear_values),
        "linear_sd": statistics.stdev(linear_values),
        "ffn_mean": statistics.mean(ffn_values),
        "ffn_sd": statistics.stdev(ffn_values),
        "mean_difference": mean_diff,
        "paired_sd": statistics.stdev(diffs),
        "median_difference": statistics.median(diffs),
        "ci95": [mean_diff - half_width, mean_diff + half_width],
        "positive": positive,
        "negative": negative,
        "tie": n - non_tie,
        "p_sign": p_sign,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_csv_rows(RUN_DIR / "summary.csv")
    assert len(rows) == 20

    pairs = []
    for seed in range(10):
        linear_row = rows[seed * 2]
        ffn_row = rows[seed * 2 + 1]
        assert linear_row["head"] == "linear" and ffn_row["head"] == "ffn"
        assert linear_row["seed"] == ffn_row["seed"] == str(seed)
        pairs.append((linear_row, ffn_row))

    stats = {}
    for metric_key in ["test_acc", "best_eva_acc", "test_loss", "best_epoch"]:
        scale = 100.0 if "acc" in metric_key else 1.0
        linear_vals = [float(a[metric_key]) * scale for a, _ in pairs]
        ffn_vals = [float(b[metric_key]) * scale for _, b in pairs]
        stats[metric_key] = compute_paired_stats(linear_vals, ffn_vals)
        print(metric_key, stats[metric_key])

    (OUTPUT_DIR / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (OUTPUT_DIR / "pairs.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "seed", "linear_test_acc", "ffn_test_acc", "linear_minus_ffn_pp",
            "linear_correct", "ffn_correct", "linear_best_epoch", "ffn_best_epoch",
            "linear_val_acc", "ffn_val_acc", "linear_test_loss", "ffn_test_loss",
            "linear_swanlab", "ffn_swanlab",
        ])
        for a, b in pairs:
            acc_l = float(a["test_acc"])
            acc_f = float(b["test_acc"])
            writer.writerow([
                a["seed"], acc_l, acc_f, (acc_l - acc_f) * 100.0,
                round(acc_l * TEST_SIZE), round(acc_f * TEST_SIZE),
                a["best_epoch"], b["best_epoch"],
                a["best_eva_acc"], b["best_eva_acc"],
                a["test_loss"], b["test_loss"],
                a["swanlab"], b["swanlab"],
            ])

    with (OUTPUT_DIR / "epochs.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "seed", "head", "epoch", "train_loss", "train_acc",
            "eva_loss", "eva_acc", "best_acc", "selected",
        ])
        for row in rows:
            epoch_file = RUN_DIR / Path(row["checkpoint"]).stem / "epochs.csv"
            for item in read_csv_rows(epoch_file):
                is_selected = int(row["best_epoch"] == item["epoch"])
                writer.writerow([
                    row["seed"], row["head"], item["epoch"],
                    item["train_loss"], item["train_acc"],
                    item["eva_loss"], item["eva_acc"], item["best_acc"],
                    is_selected,
                ])

    print("统计完成，结果已写入", OUTPUT_DIR)


if __name__ == "__main__":
    main()
