#!/usr/bin/env python3
"""linear_polarity.py — 语义层第三选项：bge 向量上的轻量线性分类头。

架构评审 P1-3：单锚点「最大余弦 + margin」在 bge 的各向异性空间里泛化有限，
而 4 分类线性头（W@x+b → softmax）零额外推理耗时、概率可校准、权重只有数 KB。

三个后端：
    ① 关键词层            occ_engine_demo.keyword_polarity
    ② 锚点最近邻（默认）   semantic_polarity.SemanticPolarity
    ③ 线性分类头（本文件） LinearPolarity          OCC_SEMANTIC_BACKEND=linear

设计约束与锚点层一致：懒加载、失败永久降级、任何异常都不冒泡到情感主链。
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Optional

from semantic_polarity import (
    DEFAULT_MAX_CHARS,
    DEFAULT_MODEL,
    SemanticHit,
    SemanticPolarity,
    build_vocabulary,
)

logger = logging.getLogger("occ.semantic.linear")

DEFAULT_HEAD_PATH = Path(__file__).resolve().parent / "occ_linear_head.npz"
DEFAULT_PROB_THRESHOLD = 0.55
LABEL_POLARITY = {"positive": 1.0, "negative": -1.0, "compassion": -1.0}


class LinearPolarity:
    """bge 向量 + softmax 线性头。接口与 SemanticPolarity 同构（state/score）。"""

    backend = "linear"

    def __init__(self, head_path: Optional[str] = None, threshold: Optional[float] = None,
                 encoder: Any = None, enabled: bool = True,
                 model: str = DEFAULT_MODEL, max_chars: int = DEFAULT_MAX_CHARS):
        self.head_path = Path(head_path) if head_path else DEFAULT_HEAD_PATH
        self.threshold = float(threshold) if threshold is not None else None
        self.max_chars = int(max_chars)
        self.enabled = enabled
        # 复用锚点层的编码器：模型加载、向量缓存、锁与降级链路都是现成的
        self._encoder = encoder or SemanticPolarity(build_vocabulary(), enabled=enabled, model=model)
        self._np: Any = None
        self._W: Any = None
        self._b: Any = None
        self._classes: list = []
        self._meta: dict = {}
        self._lock = threading.RLock()
        self._state = "init"
        self._unavailable_reason: Optional[str] = None

    # ------------------------------------------------------------------ 状态
    @property
    def state(self) -> str:
        if self._state in ("ready", "unavailable"):
            return self._state
        return getattr(self._encoder, "state", "init")

    @property
    def unavailable_reason(self) -> Optional[str]:
        return self._unavailable_reason or getattr(self._encoder, "unavailable_reason", None)

    @property
    def model_name(self) -> str:
        return getattr(self._encoder, "model_name", DEFAULT_MODEL)

    def disable(self, reason: str = "disabled by caller") -> None:
        with self._lock:
            if self._state != "unavailable":
                self._state = "unavailable"
                self._unavailable_reason = reason
                logger.warning("occ.semantic.linear: 线性头已关闭（%s）", reason)

    def _mark_unavailable(self, reason: str) -> None:
        self._state = "unavailable"
        self._unavailable_reason = reason
        logger.warning("occ.semantic.linear: 线性头不可用（%s），退回纯关键词", reason)

    # ------------------------------------------------------------------ 加载
    def _ensure_ready(self) -> bool:
        with self._lock:
            if self._state == "ready":
                return True
            if self._state == "unavailable":
                return False
            try:
                if not self.enabled:
                    raise RuntimeError("enabled=False")
                if not self._encoder._ensure_ready():
                    raise RuntimeError(f"编码器不可用: {self._encoder.unavailable_reason}")
                self._load_head()
            except Exception as exc:  # noqa: BLE001 — 任何故障都只降级
                self._mark_unavailable(f"{type(exc).__name__}: {exc}")
                return False
            self._state = "ready"
            logger.info("occ.semantic.linear: 线性头就绪 classes=%s threshold=%.2f dim=%d",
                        self._classes, self.threshold, self._W.shape[1])
            return True

    def _load_head(self) -> None:
        import numpy as np  # noqa: PLC0415

        path = self.head_path
        if not path.exists():
            raise RuntimeError(f"权重缺失（先跑 train_linear_head.py）: {path}")
        with np.load(path, allow_pickle=False) as data:
            W = np.asarray(data["W"], dtype=np.float32)
            b = np.asarray(data["b"], dtype=np.float32)
            classes = [str(c) for c in data["classes"]]
            meta = json.loads(str(data["meta"])) if "meta" in data else {}
        if W.ndim != 2 or W.shape[0] != len(classes) or b.shape[0] != len(classes):
            raise ValueError(f"权重形状不符: W={W.shape} b={b.shape} classes={classes}")
        dim = int(self._encoder._vectors["positive"].shape[1])   # noqa: SLF001 — 同族模块
        if W.shape[1] != dim:
            raise ValueError(f"权重维度 {W.shape[1]} 与模型维度 {dim} 不一致")
        self._np, self._W, self._b, self._classes, self._meta = np, W, b, classes, meta
        if self.threshold is None:
            self.threshold = float(meta.get("threshold", DEFAULT_PROB_THRESHOLD))

    # ------------------------------------------------------------------ 判定
    def score(self, text: str) -> Optional[SemanticHit]:
        """返回最可能的语义类命中；neutral / 置信度不足 / 不可用 → None。"""
        if not isinstance(text, str) or not self._ensure_ready():
            return None
        text = text.strip()[: self.max_chars]
        if not text or not any(ch.isalnum() for ch in text):
            return None
        try:
            enc = self._encoder
            with enc._lock:                                   # noqa: SLF001 — 复用编码器锁
                if enc.state != "ready" or enc._vectors is None:
                    return None
                q = enc._embed_query(text)                    # noqa: SLF001
            logits = self._W @ q + self._b
            logits = logits - logits.max()
            probs = self._np.exp(logits)
            probs = probs / probs.sum()
        except Exception as exc:  # noqa: BLE001 — 推理故障 → 降级，不冒泡
            with self._lock:
                self._mark_unavailable(f"推理失败 {type(exc).__name__}: {exc}")
            return None

        idx = int(probs.argmax())
        label = self._classes[idx]
        conf = float(probs[idx])
        if label in ("neutral", "sarcasm") or conf < self.threshold:
            return None          # 反讽/中性：不给极性，宁可不加分也不错加分
        strength = 0.5 + 0.5 * (conf - self.threshold) / max(1e-6, 1.0 - self.threshold)
        return SemanticHit(label=label, polarity=LABEL_POLARITY[label] * strength,
                           similarity=conf, entry=f"linear:{label} p={conf:.2f}")


__all__ = ["LinearPolarity", "DEFAULT_HEAD_PATH", "DEFAULT_PROB_THRESHOLD"]
