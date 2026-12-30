"""PyTorch 模型定义：TextCNN 基线、BERT 冻结特征提取、BERT 选择性微调。

训练与推理共同导入本文件，确保 num_classes 与结构完全一致。
"""
import torch
import torch.nn as nn
from transformers import AutoModel

from config import BERT_NAME


class TextCNN(nn.Module):
    """字符级 TextCNN：Embedding + 多尺度 1D 卷积 + 全局最大池化 + MLP。"""

    def __init__(self, vocab_size: int, embed_dim: int = 128, num_filters: int = 64,
                 kernel_sizes=(2, 3, 4), num_classes: int = 2, dropout: float = 0.3, pad_idx: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, k, padding=k // 2) for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(num_filters * len(kernel_sizes), 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        x = self.embedding(input_ids).transpose(1, 2)  # [B, E, L]
        feats = [torch.relu(conv(x)).max(dim=2).values for conv in self.convs]
        h = torch.cat(feats, dim=1)
        return self.classifier(self.dropout(h))


class BertClassifier(nn.Module):
    """BERT + [CLS] 分类头；支持冻结主干与选择性解冻最后 N 层。"""

    def __init__(self, num_classes: int = 2, unfreeze_layers: int = 0, dropout: float = 0.3,
                 bert_name: str = BERT_NAME):
        super().__init__()
        # eager 注意力实现支持 output_attentions=True（用于 Attention 关键词可解释性）
        self.bert = AutoModel.from_pretrained(bert_name, attn_implementation="eager")
        self.unfreeze_layers = unfreeze_layers
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.bert.config.hidden_size * 2, num_classes),
        )
        self.freeze_policy(unfreeze_layers)

    def freeze_policy(self, unfreeze_layers: int):
        for p in self.bert.parameters():
            p.requires_grad = False
        if unfreeze_layers > 0:
            for layer in self.bert.encoder.layer[-unfreeze_layers:]:
                for p in layer.parameters():
                    p.requires_grad = True
            for p in self.bert.pooler.parameters():
                p.requires_grad = True

    def forward(self, input_ids, attention_mask=None, token_type_ids=None, output_attentions=False):
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_attentions=output_attentions,
        )
        # 使用 mean pooling + [CLS] 拼接，兼顾整体语义与句向量
        mask = attention_mask.unsqueeze(-1).float()
        mean_pool = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        feat = torch.cat([out.pooler_output, mean_pool], dim=1)
        logits = self.classifier(feat)
        if output_attentions:
            return logits, out.attentions
        return logits

    def trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def total_params(self):
        return sum(p.numel() for p in self.parameters())


def build_model(kind: str, cfg: dict, vocab_size: int | None = None):
    if kind == "TextCNN":
        return TextCNN(
            vocab_size=vocab_size,
            embed_dim=cfg["embed_dim"],
            num_filters=cfg["num_filters"],
            kernel_sizes=cfg["kernel_sizes"],
            dropout=cfg["dropout"],
        )
    return BertClassifier(
        num_classes=2,
        unfreeze_layers=cfg.get("unfreeze_layers", 0),
        dropout=cfg["dropout"],
    )
