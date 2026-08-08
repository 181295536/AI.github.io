from __future__ import annotations

import argparse
from pathlib import Path

from app.ml.training import train_model

BASE_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 RNN 歌词生成模型")
    parser.add_argument("--corpus", type=Path, default=BASE_DIR / "data" / "lyrics.txt")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "model" / "lyrics_rnn.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    def show_progress(epoch: int, total: int, loss: float) -> None:
        print(f"Epoch {epoch:>3}/{total} | loss: {loss:.4f}")

    result = train_model(
        args.corpus,
        args.output,
        epochs=args.epochs,
        sequence_length=args.sequence_length,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        progress=show_progress,
    )
    print(f"\n训练完成，模型已保存到：{args.output}")
    print(result)


if __name__ == "__main__":
    main()

