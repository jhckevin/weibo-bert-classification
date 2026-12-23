from __future__ import annotations
# 避免低版本py，比如3.7报错

import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from transformers import BertTokenizer

# 定位当前目录
DATASET = Path(__file__).resolve().parent / "dataset"
SPLITS = ("train", "eva", "test")

# 训练集共有 15 类，100....116（没有105和111），元组下标就是模型输出的列号，例如第 6 号下标对应 107（汽车）
ID_TO_CODE = (100, 101, 102, 103, 104, 106, 107, 108, 109, 110, 112, 113, 114, 115, 116)
CODE_TO_ID = {code: index for index, code in enumerate(ID_TO_CODE)}
NUM_LABELS = len(ID_TO_CODE)


def load_csv(path: Path) -> list[tuple[str, int]]:
    """读取原始样本"""
    samples = []

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            title = row["标题"]
            code = int(row["分类code"])
            samples.append((title, code))

    return samples


class NewsDataset(Dataset):
    """单条样本类"""

    def __init__(self, split: str):
        self.split = split
        self.samples = load_csv(DATASET / split / f"{split}.csv")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[str, int]:
        title, code = self.samples[index]
        return title, CODE_TO_ID[code]


tokenizer = BertTokenizer.from_pretrained("google-bert/bert-base-chinese")
max_length = 64


def collate_batch(batch):
    # DataLoader 取出多条新闻后，会把它们放在一个列表里传进来。
    # 例如 [("标题甲", 6), ("标题乙", 4)] 拆成 ("标题甲", "标题乙") 和 (6, 4)。
    titles, labels = zip(*batch)

    # 一次处理整批标题。分词器会自动加上 [CLS] 和 [SEP]。
    inputs = tokenizer(
        list(titles),
        padding=True,           # 短标题补到这一批中最长的长度
        truncation=True,        # 超过长度上限的标题会被截断
        max_length=max_length,  # 上限包含 [CLS] 和 [SEP]
        return_tensors="pt"     # 返回 PyTorch 张量
    )

    # 每条新闻对应一个类别下标，顺序和标题一致。
    inputs["labels"] = torch.tensor(labels)
    return inputs
