"""运行三组分类头 Dropout 实验。每组都从同一份中文 BERT 预训练权重开始。"""

import csv
from datetime import datetime
from common import WORK, run_experiment


def main():
    # 同一次对比共用时间戳。再次运行时会新建目录，保留上次的结果。
    time_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = WORK / "checkpoint" / "experiment" / "dropout" / time_name
    root.mkdir(parents=True)

    with (root / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["dropout", "best_epoch", "best_eva_acc", "test_loss", "test_acc"])

        for dropout in [0.2, 0.3, 0.5]:
            result = run_experiment(dropout, root / str(dropout))
            writer.writerow([dropout, *result])
            file.flush()


if __name__ == "__main__":
    main()
