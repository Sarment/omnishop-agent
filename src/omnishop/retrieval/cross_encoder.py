"""Local CPU ONNX Cross-Encoder reranker & NLI faithfulness verifier."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class OnnxPreset:
    model_id: str
    revision: str
    weights_file: str
    task: str  # "rerank" | "nli"
    max_length: int = 256


PRESETS: dict[str, OnnxPreset] = {
    "minilm": OnnxPreset(
        model_id="cross-encoder/ms-marco-MiniLM-L6-v2",
        revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
        weights_file="onnx/model_qint8_arm64.onnx",
        task="rerank",
        max_length=256,
    ),
    "mxbai": OnnxPreset(
        model_id="mixedbread-ai/mxbai-rerank-base-v1",
        revision="800f24c113213a187e65bde9db00c15a2bb12738",
        weights_file="onnx/model_quantized.onnx",
        task="rerank",
        max_length=256,
    ),
    "nli": OnnxPreset(
        model_id="cross-encoder/nli-deberta-v3-small",
        revision="fa2804872c3b4bd748f38c0185cc85775361e735",
        weights_file="onnx/model_qint8_arm64.onnx",
        task="nli",
        max_length=256,
    ),
}


def _resolve_preset_files(
    preset_name: str,
    *,
    local_dir: Path | None = None,
    local_files_only: bool = True,
) -> tuple[OnnxPreset, Path, Path, Path]:
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown cross-encoder preset: {preset_name!r}")
    spec = PRESETS[preset_name]
    if local_dir is not None:
        base = Path(local_dir)
        cfg = base / "config.json"
        tok = base / "tokenizer.json"
        weights = base / spec.weights_file
        if not weights.is_file():
            weights = next((base / "onnx").glob("*.onnx"))
        return spec, cfg, tok, weights

    from huggingface_hub import hf_hub_download

    cfg = Path(hf_hub_download(spec.model_id, "config.json", revision=spec.revision, local_files_only=local_files_only))
    tok = Path(hf_hub_download(spec.model_id, "tokenizer.json", revision=spec.revision, local_files_only=local_files_only))
    weights = Path(
        hf_hub_download(spec.model_id, spec.weights_file, revision=spec.revision, local_files_only=local_files_only)
    )
    return spec, cfg, tok, weights


class LocalOnnxCrossEncoder:
    """Thread-safe local ONNX Runtime cross-encoder for two-stage reranking and NLI."""

    def __init__(
        self,
        preset_name: str = "mxbai",
        *,
        local_dir: Path | None = None,
        local_files_only: bool = True,
        intra_threads: int = 4,
    ):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        spec, cfg_path, tok_path, weights_path = _resolve_preset_files(
            preset_name,
            local_dir=local_dir,
            local_files_only=local_files_only,
        )
        self.preset_name = preset_name
        self.model_id = spec.model_id
        self.task = spec.task
        self.max_length = spec.max_length
        self.config = json.loads(cfg_path.read_text(encoding="utf-8"))

        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.tokenizer.enable_truncation(max_length=self.max_length)
        pad_tok = self.config.get("pad_token", "[PAD]")
        pad_id = self.tokenizer.token_to_id(pad_tok)
        if pad_id is None:
            pad_id = int(self.config.get("pad_token_id") or 0)
        self.tokenizer.enable_padding(pad_id=pad_id)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(intra_threads))
        self.session = ort.InferenceSession(
            str(weights_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {item.name for item in self.session.get_inputs()}

        id2label = {int(k): str(v).lower() for k, v in (self.config.get("id2label") or {}).items()}
        self.id2label = id2label
        self.entailment_idx = next((idx for idx, lbl in id2label.items() if "entail" in lbl), 1)
        self.contradiction_idx = next((idx for idx, lbl in id2label.items() if "contradict" in lbl), 0)
        self.neutral_idx = next((idx for idx, lbl in id2label.items() if "neutral" in lbl), 2)

    def _run_logits(self, pairs: Sequence[tuple[str, str]], *, batch_size: int = 16) -> np.ndarray:
        if not pairs:
            return np.zeros((0, 1), dtype=np.float32)
        chunks: list[np.ndarray] = []
        bs = max(1, int(batch_size))
        for start in range(0, len(pairs), bs):
            batch_pairs = list(pairs[start : start + bs])
            encoded = self.tokenizer.encode_batch(batch_pairs)
            feeds: dict[str, np.ndarray] = {}
            for name, attr in (
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            ):
                if name in self.input_names:
                    feeds[name] = np.array([getattr(item, attr) for item in encoded], dtype=np.int64)
            logits = self.session.run(None, feeds)[0]
            chunks.append(np.asarray(logits, dtype=np.float32))
        return np.vstack(chunks)

    def score_pairs(self, pairs: Sequence[tuple[str, str]], *, batch_size: int = 16) -> list[float]:
        """Return relevance scores (rerank) or entailment probabilities (nli) for text pairs."""
        if not pairs:
            return []
        logits = self._run_logits(pairs, batch_size=batch_size)
        if self.task == "nli" and logits.shape[1] >= 2:
            shifted = logits - logits.max(axis=1, keepdims=True)
            probs = np.exp(shifted)
            probs = probs / probs.sum(axis=1, keepdims=True)
            return [float(v) for v in probs[:, self.entailment_idx]]
        return [float(v) for v in logits[:, 0]]

    def predict_nli(self, pairs: Sequence[tuple[str, str]], *, batch_size: int = 16) -> list[dict[str, Any]]:
        """Return full NLI label probabilities {label, entailment, contradiction, neutral}."""
        if not pairs:
            return []
        logits = self._run_logits(pairs, batch_size=batch_size)
        shifted = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(shifted)
        probs = probs / probs.sum(axis=1, keepdims=True)
        results: list[dict[str, Any]] = []
        for row in probs:
            ent = float(row[self.entailment_idx])
            con = float(row[self.contradiction_idx])
            neu = float(row[self.neutral_idx]) if self.neutral_idx < len(row) else max(0.0, 1.0 - ent - con)
            top_idx = int(np.argmax(row))
            results.append(
                {
                    "label": self.id2label.get(top_idx, str(top_idx)),
                    "entailment": round(ent, 4),
                    "contradiction": round(con, 4),
                    "neutral": round(neu, 4),
                }
            )
        return results

    def rerank(
        self,
        query: str,
        documents: Sequence[tuple[str, str]],
        *,
        top_k: int | None = None,
        batch_size: int = 16,
    ) -> list[tuple[str, float]]:
        """Rerank (doc_id, text) candidates descending by cross-encoder relevance score."""
        if not documents:
            return []
        pairs = [(query, text) for _, text in documents]
        scores = self.score_pairs(pairs, batch_size=batch_size)
        ranked = sorted(
            ((doc_id, float(score)) for (doc_id, _), score in zip(documents, scores)),
            key=lambda item: (-item[1], item[0]),
        )
        if top_k is not None:
            return ranked[: max(0, int(top_k))]
        return ranked


@lru_cache(maxsize=8)
def load_default_reranker(
    preset: str = "mxbai",
    *,
    local_files_only: bool = True,
) -> LocalOnnxCrossEncoder | None:
    """Safely load a cached local ONNX cross-encoder reranker, returning None if unavailable."""
    try:
        return LocalOnnxCrossEncoder(preset, local_files_only=local_files_only)
    except Exception:
        return None


@lru_cache(maxsize=2)
def load_default_nli_verifier(*, local_files_only: bool = True) -> LocalOnnxCrossEncoder | None:
    """Safely load the cached DeBERTa-v3-small ONNX NLI verifier, returning None if unavailable."""
    try:
        return LocalOnnxCrossEncoder("nli", local_files_only=local_files_only)
    except Exception:
        return None
