"""只改变一个变量。先比较两个分类头，再分别比较学习率和批量大小。"""

import csv
from datetime import datetime
from common import WORK, run_experiment


def make_plan():
    # 第一项是实验项目，后两项分别是学习率和 batch size。
    # 四组分类头基线同时也是学习率和 batch size 实验的中间档。
    settings = [
        ("head", 2e-5, 32),
        ("learning_rate", 1e-5, 32),
        ("learning_rate", 3e-5, 32),
        ("batch_size", 2e-5, 16),
        ("batch_size", 2e-5, 64),
    ]

    plan = []
    for project, lr, batch_size in settings:
        for dropout in [0.1, 0.3]:
            for head in ["linear", "ffn"]:
                plan.append((project, head, dropout, lr, batch_size))
    return plan


def main():
    # 每个项目直接存放 .pt 文件。日志单独存放，便于对照各次运行。
    root = WORK / "checkpoint" / "experiment"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    records = root / "records" / stamp
    records.mkdir(parents=True)
    print("本次实验记录目录", records)

    with (records / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["project", "head", "dropout", "lr", "batch_size", "best_epoch",
                         "best_eva_acc", "test_loss", "test_acc", "checkpoint", "swanlab"])

        for project, head, dropout, lr, batch_size in make_plan():
            name = f"{head}_d{dropout}_lr{lr}_bs{batch_size}"
            print(f"\n===== {project} | {name} =====")
            folder = root / project
            folder.mkdir(exist_ok=True)
            weight_path = folder / f"{name}_{stamp}.pt"
            save_dir = records / name

            # 每组重新加载预训练模型。每次调用都会创建新的 SwanLab 实验。
            best_epoch, best_acc, test_loss, test_acc = run_experiment(
                dropout=dropout,
                save_dir=save_dir,
                head=head,
                learning_rate=lr,
                batch_size=batch_size,
                weight_path=weight_path,
                name=name
            )
            url = (save_dir / "swanlab.txt").read_text(encoding="utf-8")
            writer.writerow([project, head, dropout, lr, batch_size, best_epoch,
                             best_acc, test_loss, test_acc, weight_path, url])
            file.flush()


if __name__ == "__main__":
    main()
