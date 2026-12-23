"""用只读推理复核多种子实验的 20 份最佳权重，并统计逐样本配对胜/平/负。"""

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

WORK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORK))

from work.dataload import NUM_LABELS, NewsDataset, collate_batch
from linear_model import LinearClassifier
from work.model import NewsClassifier

RECORDS_ROOT = WORK / "checkpoint" / "experiment" / "records"
RUN_DIR = RECORDS_ROOT / "MS_20261223_142250"
OUTPUT_DIR = RECORDS_ROOT / "MS_20261223_1421"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (RUN_DIR / "summary.csv").open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_dataset = NewsDataset("test")
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        collate_fn=collate_batch,
    )

    # 先把测试集批次搬到设备上，后面 20 份权重共用
    batches = []
    labels = []
    for batch in test_loader:
        batches.append((
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            batch["token_type_ids"].to(device),
        ))
        labels.extend(batch["labels"].tolist())

    predictions = {}
    for head in ["linear", "ffn"]:
        if head == "linear":
            model = LinearClassifier(num_labels=NUM_LABELS, dropout=0.3)
        else:
            model = NewsClassifier(num_labels=NUM_LABELS, dropout=0.3)
        model = model.to(device)
        model.eval()

        for row in rows:
            if row["head"] != head:
                continue
            state_dict = torch.load(row["checkpoint"], map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict)

            preds = []
            with torch.no_grad():
                for input_ids, attention_mask, token_type_ids in batches:
                    logits = model(input_ids, attention_mask, token_type_ids)
                    preds.extend(logits.argmax(dim=1).tolist())

            correct = sum(p == y for p, y in zip(preds, labels))
            expected = round(float(row["test_acc"]) * len(labels))
            assert correct == expected
            predictions[(int(row["seed"]), head)] = preds
            print(f"复核通过 | head={head} | seed={row['seed']} | correct={correct}/{len(labels)}")

        del model

    keys = [(seed, head) for seed in range(10) for head in ["linear", "ffn"]]
    with (OUTPUT_DIR / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["test_row", "label"] + [f"{head}_{seed}" for seed, head in keys])
        for index, label in enumerate(labels):
            writer.writerow([index + 1, label] + [predictions[key][index] for key in keys])

    # 计算逐样本配对差异（+1 表示 Linear 对而 FFN 错，-1 表示相反）
    pred_matrix = np.array([predictions[key] for key in keys])
    correct_matrix = (pred_matrix == np.array(labels)).astype(np.int16)
    diff_matrix = correct_matrix[::2] - correct_matrix[1::2]

    print(f"配对平均差: {diff_matrix.mean() * 100:.2f} 个百分点")
    print("逐样本胜/平/负:", int((diff_matrix.sum(0) > 0).sum()),
          int((diff_matrix.sum(0) == 0).sum()), int((diff_matrix.sum(0) < 0).sum()))


if __name__ == "__main__":
    main()
