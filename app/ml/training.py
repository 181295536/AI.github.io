from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from app.ml.data import LyricsDataset, load_corpus
from app.ml.model import ModelConfig, TextGenerator

ProgressCallback = Callable[[int, int, float], None]


def train_model(
    corpus_path: str | Path,
    model_path: str | Path,
    *,
    epochs: int = 30,
    sequence_length: int = 16,
    batch_size: int = 16,
    learning_rate: float = 0.003,
    seed: int = 42,
    progress: ProgressCallback | None = None,
) -> dict[str, float | int | str]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocabulary, corpus_indices, word_to_index = load_corpus(corpus_path)
    dataset = LyricsDataset(corpus_indices, sequence_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    config = ModelConfig()
    model = TextGenerator(len(vocabulary), config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    started_at = time.perf_counter()
    last_loss = 0.0

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        batches = 0
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            hidden = model.init_hidden(inputs.size(0), device)
            logits, _ = model(inputs, hidden)
            loss = criterion(logits.reshape(-1, len(vocabulary)), targets.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            batches += 1

        last_loss = total_loss / max(batches, 1)
        if progress:
            progress(epoch, epochs, last_loss)

    target = Path(model_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "vocabulary": vocabulary,
            "word_to_index": word_to_index,
            "model_config": model.config_dict(),
            "training": {
                "epochs": epochs,
                "sequence_length": sequence_length,
                "final_loss": last_loss,
                "corpus_path": str(Path(corpus_path)),
            },
        },
        target,
    )

    return {
        "vocab_size": len(vocabulary),
        "samples": len(dataset),
        "final_loss": round(last_loss, 4),
        "seconds": round(time.perf_counter() - started_at, 2),
        "device": str(device),
    }

