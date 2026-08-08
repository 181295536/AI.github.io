from __future__ import annotations

import threading
from pathlib import Path

import jieba
import torch

from app.ml.data import NEWLINE_TOKEN, UNK_TOKEN
from app.ml.model import ModelConfig, TextGenerator


class ModelNotReadyError(RuntimeError):
    pass


class LyricsGenerator:
    """线程安全的模型加载与推理服务。"""

    def __init__(self, model_path: str | Path, corpus_path: str | Path | None = None) -> None:
        self.model_path = Path(model_path)
        self.corpus_path = Path(corpus_path) if corpus_path else None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.Lock()
        self._model: TextGenerator | None = None
        self._vocabulary: list[str] = []
        self._word_to_index: dict[str, int] = {}
        self._training_info: dict[str, object] = {}

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if not self.model_path.exists():
            raise ModelNotReadyError(
                f"未找到模型文件 {self.model_path}，请先运行 python train.py"
            )
        with self._lock:
            checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=True)
            if "model_state" in checkpoint:
                model_state = checkpoint["model_state"]
                config = ModelConfig(**checkpoint.get("model_config", {}))
                vocabulary = checkpoint["vocabulary"]
                word_to_index = checkpoint["word_to_index"]
                training_info = checkpoint.get("training", {})
            else:
                model_state, vocabulary, config = self._load_legacy_checkpoint(checkpoint)
                word_to_index = {word: index for index, word in enumerate(vocabulary)}
                training_info = {
                    "format": "legacy-state-dict",
                    "corpus_path": str(self.corpus_path),
                }
            model = TextGenerator(len(vocabulary), config)
            model.load_state_dict(model_state)
            model.to(self.device).eval()
            self._model = model
            self._vocabulary = vocabulary
            self._word_to_index = word_to_index
            self._training_info = training_info

    def _load_legacy_checkpoint(
        self, checkpoint: dict[str, torch.Tensor]
    ) -> tuple[dict[str, torch.Tensor], list[str], ModelConfig]:
        """兼容原脚本通过 torch.save(model.state_dict()) 保存的模型。"""
        if not self.corpus_path or not self.corpus_path.exists():
            raise ModelNotReadyError("旧版模型需要原训练语料来重建词表，请设置 LYRICS_CORPUS_PATH")
        if "ebd.weight" not in checkpoint or "out.weight" not in checkpoint:
            raise ModelNotReadyError("无法识别模型文件格式")

        vocabulary: list[str] = []
        seen: set[str] = set()
        with self.corpus_path.open("r", encoding="utf-8") as corpus:
            for line in corpus:
                for token in jieba.lcut(line):
                    if token not in seen:
                        seen.add(token)
                        vocabulary.append(token)

        expected_size = checkpoint["ebd.weight"].shape[0]
        if len(vocabulary) != expected_size:
            raise ModelNotReadyError(
                f"词表与模型不匹配：模型需要 {expected_size} 词，当前语料得到 {len(vocabulary)} 词"
            )

        layer_indices = {
            int(key.rsplit("_l", 1)[1])
            for key in checkpoint
            if key.startswith("rnn.weight_ih_l")
        }
        config = ModelConfig(
            embedding_dim=checkpoint["ebd.weight"].shape[1],
            hidden_dim=checkpoint["rnn.weight_hh_l0"].shape[1],
            num_layers=len(layer_indices),
        )
        remapped: dict[str, torch.Tensor] = {}
        for key, value in checkpoint.items():
            if key == "ebd.weight":
                key = "embedding.weight"
            elif key.startswith("out."):
                key = key.replace("out.", "output.", 1)
            remapped[key] = value
        return remapped, vocabulary, config

    def status(self) -> dict[str, object]:
        return {
            "ready": self.is_ready,
            "model_path": str(self.model_path),
            "corpus_path": str(self.corpus_path) if self.corpus_path else None,
            "vocab_size": len(self._vocabulary),
            "device": str(self.device),
            "training": self._training_info,
        }

    @torch.inference_mode()
    def generate(
        self,
        start_text: str,
        length: int,
        temperature: float = 0.85,
        top_k: int = 12,
        seed: int | None = None,
    ) -> str:
        if not self._model:
            self.load()
        assert self._model is not None

        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        else:
            generator = None

        prefix_tokens = [token for token in jieba.lcut(start_text.strip()) if token.strip()]
        if not prefix_tokens:
            raise ValueError("起始词不能为空")

        unknown_index = self._word_to_index.get(UNK_TOKEN)
        input_indices: list[int] = []
        for token in prefix_tokens:
            if token in self._word_to_index:
                input_indices.append(self._word_to_index[token])
            else:
                input_indices.extend(
                    self._word_to_index[character]
                    for character in token
                    if character in self._word_to_index
                )
        if not input_indices:
            # 保留用户原始起始文字用于展示，以常见词作为模型上下文兜底。
            input_indices = [self._word_to_index.get("我", 0)]
        hidden = self._model.init_hidden(1, self.device)
        logits: torch.Tensor | None = None

        # 依次喂入完整前缀，使隐藏状态包含用户输入的上下文。
        for word_index in input_indices:
            inputs = torch.tensor([[word_index]], dtype=torch.long, device=self.device)
            logits, hidden = self._model(inputs, hidden)

        generated_tokens: list[str] = []
        previous_index = input_indices[-1]
        for _ in range(length):
            assert logits is not None
            scores = logits[0, -1] / temperature
            if unknown_index is not None:
                scores[unknown_index] = -torch.inf
            if top_k < scores.numel():
                top_values, top_indices = torch.topk(scores, top_k)
                probabilities = torch.softmax(top_values, dim=-1)
                selected = torch.multinomial(probabilities, 1, generator=generator)
                next_index = top_indices[selected].item()
            else:
                probabilities = torch.softmax(scores, dim=-1)
                next_index = torch.multinomial(probabilities, 1, generator=generator).item()

            token = self._vocabulary[next_index]
            generated_tokens.append(token)
            previous_index = next_index
            inputs = torch.tensor([[previous_index]], dtype=torch.long, device=self.device)
            logits, hidden = self._model(inputs, hidden)

        return self._format_lyrics(start_text.strip(), generated_tokens)

    @staticmethod
    def _format_lyrics(start_text: str, tokens: list[str]) -> str:
        punctuation = set("，。！？；：、,.!?;:）】》」』")
        opening = set("（【《「『")
        text = start_text
        for token in tokens:
            if token == NEWLINE_TOKEN:
                text = text.rstrip() + "\n"
            elif token in punctuation:
                text = text.rstrip() + token
            elif text and not text.endswith(("\n", *opening)) and token not in punctuation:
                text += token
            else:
                text += token
        return "\n".join(line.strip() for line in text.splitlines() if line.strip())
