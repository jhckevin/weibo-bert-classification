"""核对多种子实验的本地记录与 SwanLab 云端曲线是否完全一致。"""

import csv
import hashlib
import json
from pathlib import Path

import swanlab

WORK = Path(__file__).resolve().parent.parent
RECORDS_ROOT = WORK / "checkpoint" / "experiment" / "records"
RUN_DIR = RECORDS_ROOT / "MS_20261223_142250"

METRIC_KEYS = [
    "train/step_loss",
    "train/step_acc",
    "train/batch_acc",
    "train/lr",
    "epoch/train_loss",
    "epoch/train_acc",
    "epoch/eva_loss",
    "epoch/eva_acc",
    "epoch/best_acc",
    "test/best_epoch",
    "test/loss",
    "test/acc",
]


def read_csv_rows(path):
    """读取 CSV 表格并返回字典列表。"""
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def main():
    summary_rows = read_csv_rows(RUN_DIR / "summary.csv")
    api = swanlab.Api()

    for row in summary_rows:
        run_name = Path(row["checkpoint"]).stem
        run_folder = RUN_DIR / run_name
        checked_path = run_folder / "checked.json"
        if checked_path.exists():
            print(f"[跳过] 已核对: seed={row['seed']} head={row['head']}")
            continue

        short_id = row["swanlab"].rstrip("/").split("/")[-1]
        remote_run = api.run(f"jhckevin/news-title-classification/{short_id}")
        assert remote_run.name == run_name
        assert remote_run.state == "FINISHED"
        assert remote_run.group == RUN_DIR.name

        series = remote_run.metrics(METRIC_KEYS)["list"]
        curves = {item["key"]: item["metrics"] for item in series}
        assert len(curves) == len(METRIC_KEYS)

        step_rows = read_csv_rows(run_folder / "steps.csv")
        epoch_rows = read_csv_rows(run_folder / "epochs.csv")
        assert len(step_rows) == 1128 and len(epoch_rows) == 12

        # 核对步级曲线
        step_pairs = [
            ("train/step_loss", "loss"),
            ("train/step_acc", "running_acc"),
            ("train/lr", "lr"),
            ("train/batch_acc", "batch_acc"),
        ]
        for metric_name, column_name in step_pairs:
            for local_row, remote_point in zip(step_rows, curves[metric_name]):
                assert int(remote_point["index"]) == int(local_row["global_step"])
                assert abs(remote_point["data"] - float(local_row[column_name])) < 1e-7

        # 核对轮级曲线
        for column_name in ["train_loss", "train_acc", "eva_loss", "eva_acc", "best_acc"]:
            for local_row, remote_point in zip(epoch_rows, curves[f"epoch/{column_name}"]):
                assert abs(remote_point["data"] - float(local_row[column_name])) < 1e-7

        # 核对测试结果与权重哈希
        test_pairs = [
            ("test/acc", "test_acc"),
            ("test/loss", "test_loss"),
            ("test/best_epoch", "best_epoch"),
        ]
        for metric_name, column_name in test_pairs:
            assert abs(curves[metric_name][0]["data"] - float(row[column_name])) < 1e-7

        best_row = max(epoch_rows, key=lambda item: float(item["eva_acc"]))
        assert best_row["epoch"] == row["best_epoch"]

        with open(row["checkpoint"], "rb") as weight_file:
            sha256 = hashlib.file_digest(weight_file, "sha256").hexdigest()

        checked_info = {
            "name": run_name,
            "group": remote_run.group,
            "url": remote_run.url,
            "state": remote_run.state,
            "counts": {key: len(points) for key, points in curves.items()},
            "sha256": sha256,
        }
        checked_path.write_text(
            json.dumps(checked_info, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[通过] seed={row['seed']} head={row['head']}")


if __name__ == "__main__":
    main()
