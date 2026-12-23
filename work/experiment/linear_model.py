import torch.nn as nn
from transformers import BertModel


class LinearClassifier(nn.Module):
    """保留 BERT 的 Pooler，直接从 768 维句向量预测 15 类。"""

    def __init__(self, num_labels, dropout):
        super().__init__()
        self.bert = BertModel.from_pretrained("google-bert/bert-base-chinese")
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask, token_type_ids):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        # 和原来的 NewsClassifier 一样，先取得每条标题的向量，再做 Dropout。
        # 唯一的结构差异是这里没有 256 维隐藏层和 GELU。
        x = outputs.pooler_output
        x = self.dropout(x)
        logits = self.classifier(x)
        return logits
