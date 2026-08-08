"""把旧版 PyTorch RNN 权重导出为 GitHub Pages 可用的 ONNX 模型。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.services.lyrics_generator import LyricsGenerator


class BrowserModel(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, token: torch.Tensor, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(token, hidden)


def main() -> None:
    parser = argparse.ArgumentParser(description="导出浏览器端歌词模型")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("D:/PythonProject/python_to_object/nlp/model/model.pth"),
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("D:/PythonProject/python_to_object/nlp/jaychou_lyrics.txt"),
    )
    parser.add_argument("--output", type=Path, default=BASE_DIR / "web-model")
    args = parser.parse_args()

    generator = LyricsGenerator(args.model, args.corpus)
    generator.load()
    model = generator._model
    if model is None:
        raise RuntimeError("模型加载失败")

    args.output.mkdir(parents=True, exist_ok=True)
    onnx_path = args.output / "lyrics_rnn.onnx"
    wrapper = BrowserModel(model.cpu()).eval()
    token = torch.zeros((1, 1), dtype=torch.long)
    hidden = torch.zeros(
        (model.config.num_layers, 1, model.config.hidden_dim), dtype=torch.float32
    )

    torch.onnx.export(
        wrapper,
        (token, hidden),
        onnx_path,
        input_names=["token", "hidden"],
        output_names=["logits", "next_hidden"],
        opset_version=17,
        dynamo=False,
    )
    (args.output / "vocabulary.json").write_text(
        json.dumps(generator._vocabulary, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    (args.output / "metadata.json").write_text(
        json.dumps(
            {
                "vocab_size": len(generator._vocabulary),
                "hidden_dim": model.config.hidden_dim,
                "num_layers": model.config.num_layers,
                "format": "word-rnn-onnx",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"ONNX: {onnx_path} ({onnx_path.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"词表: {len(generator._vocabulary)} 词")


if __name__ == "__main__":
    main()
