"""第 1 步：把验证集、测试集转换成与现有 train_3k.csv 相同的八列。"""

import csv
from pathlib import Path
from shutil import copyfile


# 当前脚本在 handle/dataset_output_csv 下，向上三层就是项目根目录。
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "dataset_raw"
READY = ROOT / "data" / "dataset_ready_csv"

HEADER = ["新闻ID", "分类code", "分类名称", "英文标签", "标题", "标题长度", "关键词", "关键词数"]

# 沿用你在训练 CSV 里使用的名称。这里保留原始分类码，之后再映射成模型所需的下标。
CATEGORY = {
    "100": "民生", "101": "文化", "102": "娱乐", "103": "体育", "104": "财经",
    "106": "房产", "107": "汽车", "108": "教育", "109": "科技", "110": "军事",
    "112": "旅游", "113": "国际", "114": "证券", "115": "农业", "116": "电竞",
}


# 验证集和测试集采用与 train_3k.csv 相同的八列。
def convert(stem, split):
    source = RAW / f"{stem}.txt"
    output = READY / f"{stem}.csv"
    target = ROOT / "work" / "dataset" / split / f"{split}.csv"

    rows = []
    with source.open("r", encoding="utf-8-sig") as file:
        for line in file:
            # 原始数据用 _!_ 分隔，最后一个字段可能是空字符串。
            news_id, code, tag, title, keywords = line.rstrip("\r\n").split("_!_")

            # 和训练集一样，统一关键词分隔符，去掉空词。标题保持原样。
            keywords = keywords.replace("，", ",").replace("、", ",")
            words = []
            for word in keywords.split(","):
                word = word.strip()
                if word:
                    words.append(word)

            # 按表头顺序组织一行数据，标题长度按字符统计。
            row = [news_id, code, CATEGORY[code], tag, title, len(title), ",".join(words), len(words)]
            rows.append(row)

    # csv.writer 会自动给包含逗号的字段加上引号。
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(HEADER)
        writer.writerows(rows)

    # 在 work 中保留一份和训练集目录结构一致的副本。
    copyfile(output, target)
    print(source.name, "转换完成，共", len(rows), "条")


if __name__ == "__main__":
    convert("dev_1k", "eva")
    convert("test_1k", "test")
