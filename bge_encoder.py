#!/usr/bin/env python3
"""bge_encoder.py — 无状态的 bge 编码器：只管模型懒加载、线程锁和向量化的 embed。

为什么单独抽出来：`SemanticPolarity`（锚点最近邻）和 `LinearPolarity`（线性分类头）
只需要同一件事——「把一句话变成单位向量」。以前线性头靠 `SemanticPolarity` 的
私有字段拿向量维度，结果冷启动时被迫把整张锚点词表 embed 一遍并写缓存，只为了
读一个 512；锚点层内部一重构，线性头就跟着挂。

本类不持有任何词表 / 权重 / 判定逻辑，两个后端平等地组合它：

    encoder = BgeEncoder()                 # 构造不做重活
    sem = SemanticPolarity(vocab, encoder=encoder)
    lin = LinearPolarity(encoder=encoder)  # 同一个模型对象、同一把锁

设计约束（与语义层一致，它是增强件不是主链）：
  - 懒加载：构造函数不碰模型，第一次 ensure_ready() 才加载
  - 失败永久降级：依赖缺失 / 模型加载失败 → 记一次原因，之后永远返回 False
  - 线程安全：所有 onnx 推理都在同一把可重入锁内（两个后端共享模型时串行化）
  - 不污染全局：不设置 HF_HUB_OFFLINE 等环境变量
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, List, Optional, Sequence

logger = logging.getLogger("occ.bge")      # 不挂在 occ.semantic 下：那边的「只告警一次」测试数的是条数

DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"
DEFAULT_MAX_CHARS = 256        # 输入截断：极性判定只看开头，省算力


class BgeEncoder:
    """本地 bge 编码器。接口：state / ensure_ready() / embed_query() / embed_documents()。"""

    def __init__(self, model: str = DEFAULT_MODEL, enabled: bool = True,
                 model_cache_dir: Optional[str] = None, max_chars: int = DEFAULT_MAX_CHARS):
        self.model_name = model
        self.enabled = enabled
        self.max_chars = int(max_chars)
        # 模型缓存目录（fastembed 的 cache_dir）：默认 ~/.cache/fastembed，
        # 可被 OCC_SEMANTIC_MODEL_CACHE / FASTEMBED_CACHE_PATH 覆盖
        self._model_cache_dir = (
            model_cache_dir or os.environ.get("OCC_SEMANTIC_MODEL_CACHE")
            or os.environ.get("FASTEMBED_CACHE_PATH")
            or os.path.join(os.path.expanduser("~"), ".cache", "fastembed"))
        self._model: Any = None
        self._np: Any = None
        self._dim = 0
        self._lock = threading.RLock()      # 叶子锁：本类内部不再获取其它对象的锁
        self._state = "init"                # init → ready / unavailable
        self._unavailable_reason: Optional[str] = None

    # ------------------------------------------------------------------ 状态
    @property
    def state(self) -> str:
        """init（未加载）/ ready / unavailable（已降级）。"""
        return self._state

    @property
    def unavailable_reason(self) -> Optional[str]:
        return self._unavailable_reason

    @property
    def cache_dir(self) -> str:
        """fastembed 模型缓存目录（fastembed 的 cache_dir）。"""
        return self._model_cache_dir

    @property
    def lock(self) -> threading.RLock:
        """推理锁。组合方直接调用 model 原生方法时必须持有它（embed_* 已自带）。"""
        return self._lock

    @property
    def model(self) -> Any:
        """已加载的 fastembed 模型对象（未就绪时为 None）。"""
        return self._model

    @property
    def np(self) -> Any:
        """numpy 模块引用（未就绪时为 None），省得组合方各自 import。"""
        return self._np

    @property
    def dim(self) -> int:
        """向量维度（未就绪时为 0）。"""
        return self._dim

    def disable(self, reason: str = "disabled by caller") -> None:
        with self._lock:
            if self._state != "unavailable":
                self._state = "unavailable"
                self._unavailable_reason = reason
                self._model = None
                logger.warning("occ.bge: 编码器已关闭（%s）", reason)

    def _mark_unavailable(self, reason: str) -> None:
        self._state = "unavailable"
        self._unavailable_reason = reason
        self._model = None
        logger.warning("occ.bge: 编码器不可用（%s）", reason)

    # ------------------------------------------------------------------ 加载
    def ensure_ready(self) -> bool:
        """懒加载：线程安全，只尝试一次，失败即永久降级。任何异常都不冒泡。"""
        with self._lock:
            if self._state == "ready":
                return True
            if self._state == "unavailable":
                return False
            if not self.enabled:
                self._mark_unavailable("enabled=False")
                return False
            try:
                self._load()
            except Exception as exc:  # noqa: BLE001 — 编码器任何故障都不能冒泡
                self._mark_unavailable(f"{type(exc).__name__}: {exc}")
                return False
            self._state = "ready"
            logger.info("occ.bge: 编码器就绪 model=%s dim=%d", self.model_name, self.dim)
            return True

    def _load(self) -> None:
        try:
            import numpy as np  # noqa: PLC0415
            from fastembed import TextEmbedding  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(f"依赖缺失（pip install fastembed）: {exc}") from exc

        self._np = np
        # 不 setdefault("HF_HUB_OFFLINE", "1")：那会污染同进程其它 HuggingFace 消费者，
        # 并让本地尚无模型缓存的新用户第一次运行必然失败（永久降级）。
        # 需要离线时由用户显式 export HF_HUB_OFFLINE=1，fastembed 会命中本地缓存。
        self._model = TextEmbedding(self.model_name, cache_dir=self._model_cache_dir)
        # 维度以模型自述为准，不写死 512（换 bge-base 就不用改代码）
        self._dim = int(getattr(self._model, "embedding_size", 0)) or 512

    # ------------------------------------------------------------------ 向量化
    def _normalize(self, mat: Any) -> Any:
        """行向量 L2 归一化（零向量防除零）→ 余弦相似度即点积。"""
        return mat / (self._np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12)

    def _check_ready(self) -> None:
        if self._state != "ready" or self._model is None:
            raise RuntimeError(f"编码器未就绪: {self._unavailable_reason or self._state}")

    def embed_query(self, text: str) -> Any:
        """单句查询向量（query 指令前缀由 fastembed 处理），已 L2 归一化。未就绪抛 RuntimeError。"""
        text = (text or "").strip()[: self.max_chars]
        with self._lock:
            self._check_ready()
            vec = next(iter(self._model.query_embed([text])))
            return self._normalize(self._np.asarray(vec, dtype=self._np.float32).reshape(1, -1))[0]

    def embed_documents(self, texts: Sequence[str]) -> List[Any]:
        """整批文档向量（未归一化，由调用方决定怎么用）。未就绪抛 RuntimeError。"""
        items = [str(t).strip()[: self.max_chars] for t in texts]
        with self._lock:
            self._check_ready()
            return [self._np.asarray(v, dtype=self._np.float32) for v in self._model.embed(items)]


__all__ = ["BgeEncoder", "DEFAULT_MODEL", "DEFAULT_MAX_CHARS"]
