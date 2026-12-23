import torch
from torch import nn
from transformers import BertModel


class NewsClassifier(nn.Module):
    def __init__(self, num_labels, dropout=0.1):
        super().__init__()
        self.bert = BertModel.from_pretrained("google-bert/bert-base-chinese")
        hidden_size = self.bert.config.hidden_size  # 768

        self.dropout = nn.Dropout(dropout)
        self.fullconnection1 = nn.Linear(hidden_size, 256)      # 第一层：768 -> 256
        self.gelu = nn.GELU()
        self.fullconnection2 = nn.Linear(256, num_labels)       # 第二层：256 -> 15

    def forward(self, input_ids, attention_mask, token_type_ids):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        x = outputs.pooler_output  # 形状: [B, 768]
        x = self.dropout(x)        # 形状: [B, 768]
        x = self.fullconnection1(x)            # 形状: [B, 256]
        x = self.gelu(x)           # 形状: [B, 256]（激活函数不改变形状）
        logits = self.fullconnection2(x)       # 形状: [B, 15]
        return logits
