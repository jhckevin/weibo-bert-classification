"""成对比较 Linear 和 FFN。在同一个种子下，两组看到的新闻顺序相同。"""

import csv
from datetime import datetime
from common import WORK, run_experiment


def main():
    # 42 已经参与过超参数选择，本次只统计 10 个新种子。
    seeds = range(10)
    learning_rate = 1e-5
    batch_size = 32
    dropout = 0.3

    # 同一次运行共用一个 SwanLab 分组，名称中标出分类头、种子和超参数。
    group = datetime.now().strftime("MS_%Y%m%d_%H%M%S")
    root = WORK / "checkpoint" / "experiment"
    records = root / "records" / group
    records.mkdir(parents=True)
    weights = root / "multi_seed"
    weights.mkdir(exist_ok=True)
    print("多种子实验记录目录", records)

    with (records / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "head", "lr", "batch_size", "dropout", "best_epoch",
                         "best_eva_acc", "test_loss", "test_acc", "checkpoint", "swanlab"])

        for seed in seeds:
            for head in ["linear", "ffn"]:
                name = f"{group}_{head}_seed{seed:02d}_lr{learning_rate}_bs{batch_size}_d{dropout}"
                save_dir = records / name
                weight_path = weights / f"{name}.pt"
                print(f"\n===== {name} =====")

                # 两个模型分别从预训练权重开始训练，不会沿用前一组训练好的参数。
                # 每步记录训练指标，每轮记录验证结果。只用最佳验证权重测一次测试集。
                best_epoch, best_acc, test_loss, test_acc = run_experiment(
                    dropout=dropout,
                    save_dir=save_dir,
                    head=head,
                    learning_rate=learning_rate,
                    batch_size=batch_size,
                    weight_path=weight_path,
                    name=name,
                    seed=seed,
                    group=group,
                    log_interval=1
                )
                url = (save_dir / "swanlab.txt").read_text(encoding="utf-8")
                writer.writerow([seed, head, learning_rate, batch_size, dropout, best_epoch,
                                 best_acc, test_loss, test_acc, weight_path, url])
                file.flush()


if __name__ == "__main__":
    main()
