"""Dataset / DataLoader：字符级 TextCNN 与 BERT 两套统一数据管道。"""
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from config import BERT_NAME, CLEAN_DATA, DATA_DIR, SEED


def load_split(split: str) -> pd.DataFrame:
    df = pd.read_csv(CLEAN_DATA, encoding="utf-8-sig")
    return df[df["split"] == split].reset_index(drop=True)


def build_char_vocab(train_texts, min_freq: int = 2):
    counter = Counter(ch for t in train_texts for ch in t)
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for ch, c in counter.most_common():
        if c >= min_freq:
            vocab[ch] = len(vocab)
    return vocab


class CharTextDataset(Dataset):
    """字符级文本数据集，用于从零训练的 TextCNN 基线。"""

    def __init__(self, df: pd.DataFrame, vocab: dict, max_length: int = 128):
        self.texts = df["text"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.vocab = vocab
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        ids = [self.vocab.get(ch, self.vocab["<UNK>"]) for ch in self.texts[idx][: self.max_length]]
        if len(ids) < self.max_length:
            ids += [self.vocab["<PAD>"]] * (self.max_length - len(ids))
        return torch.tensor(ids, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)


class BertTextDataset(Dataset):
    """BERT 文本数据集；训练时可启用随机词遮盖（Random Token Masking）增强。"""

    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int = 128, mask_prob: float = 0.0):
        self.texts = df["text"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mask_prob = mask_prob
        self.mask_id = tokenizer.mask_token_id

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze(0)
        if self.mask_prob > 0:
            # 仅对非特殊 token 做随机遮盖，避免破坏 [CLS]/[SEP]/[PAD]
            special = set(self.tokenizer.all_special_ids)
            mask = (torch.rand(input_ids.shape) < self.mask_prob) & ~torch.isin(input_ids, torch.tensor(list(special)))
            input_ids = torch.where(mask, torch.full_like(input_ids, self.mask_id), input_ids)
        return {
            "input_ids": input_ids,
            "attention_mask": enc["attention_mask"].squeeze(0),
            "token_type_ids": enc["token_type_ids"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def get_tokenizer():
    return AutoTokenizer.from_pretrained(BERT_NAME)


def save_vocab(vocab: dict, path: Path | None = None):
    path = path or (DATA_DIR / "char_vocab.json")
    path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    return path


def load_vocab(path: Path | None = None):
    path = path or (DATA_DIR / "char_vocab.json")
    return json.loads(path.read_text(encoding="utf-8"))


def seed_everything(seed: int = SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
