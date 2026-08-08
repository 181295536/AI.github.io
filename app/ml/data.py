from __future__ import annotations

from collections import Counter
from pathlib import Path

import jieba
import torch
from torch.utils.data import Dataset

UNK_TOKEN = "<UNK>"
NEWLINE_TOKEN = "\n"


def tokenize_text(text: str) -> list[str]:
    """分词，同时把换行保留为可学习的歌词结构。"""
    tokens: list[str] = []
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    for index, line in enumerate(lines):
        tokens.extend(token for token in jieba.lcut(line.strip()) if token.strip())
        if index < len(lines) - 1:
            tokens.append(NEWLINE_TOKEN)
    return tokens


def build_vocabulary(tokens: list[str]) -> tuple[list[str], dict[str, int]]:
    if not tokens:
        raise ValueError("训练语料为空，无法构建词表")
    # 频率高的词排在前面；相同频率按首次出现顺序排列，便于复现。
    counts = Counter(tokens)
    first_seen = {token: index for index, token in enumerate(tokens)}
    words = sorted(counts, key=lambda token: (-counts[token], first_seen[token]))
    vocabulary = [UNK_TOKEN, *words]
    return vocabulary, {word: index for index, word in enumerate(vocabulary)}


def load_corpus(path: str | Path) -> tuple[list[str], list[int], dict[str, int]]:
    text = Path(path).read_text(encoding="utf-8")
    tokens = tokenize_text(text)
    vocabulary, word_to_index = build_vocabulary(tokens)
    corpus_indices = [word_to_index[token] for token in tokens]
    return vocabulary, corpus_indices, word_to_index


class LyricsDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """使用滑动窗口构建“当前词预测下一个词”的训练样本。"""

    def __init__(self, corpus_indices: list[int], sequence_length: int = 16) -> None:
        if sequence_length < 2:
            raise ValueError("sequence_length 必须至少为 2")
        if len(corpus_indices) <= sequence_length:
            raise ValueError("语料太短，必须长于 sequence_length")
        self.corpus_indices = corpus_indices
        self.sequence_length = sequence_length

    def __len__(self) -> int:
        return len(self.corpus_indices) - self.sequence_length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = max(0, min(index, len(self) - 1))
        end = start + self.sequence_length
        x = self.corpus_indices[start:end]
        y = self.corpus_indices[start + 1 : end + 1]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

