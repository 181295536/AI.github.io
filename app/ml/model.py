from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    embedding_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 1


class TextGenerator(nn.Module):
    """基于词粒度 RNN 的歌词生成模型。"""

    def __init__(self, vocab_size: int, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        self.embedding = nn.Embedding(vocab_size, self.config.embedding_dim)
        self.rnn = nn.RNN(
            self.config.embedding_dim,
            self.config.hidden_dim,
            self.config.num_layers,
            batch_first=True,
        )
        self.output = nn.Linear(self.config.hidden_dim, vocab_size)

    def forward(
        self, inputs: torch.Tensor, hidden: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.embedding(inputs)
        output, hidden = self.rnn(embedded, hidden)
        return self.output(output), hidden

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(
            self.config.num_layers,
            batch_size,
            self.config.hidden_dim,
            device=device,
        )

    def config_dict(self) -> dict[str, int]:
        return asdict(self.config)

