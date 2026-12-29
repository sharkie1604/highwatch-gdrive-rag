from __future__ import annotations

import copy
import json
import threading
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

import numpy as np

from api import config as C


def normalize_query(query: str) -> str:
    return " ".join((query or "").strip().lower().split())


def normalize_filters(filters: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not filters:
        return {}
    clean: Dict[str, Any] = {}
    for key, val in filters.items():
        if val is None:
            continue
        if isinstance(val, str):
            stripped = val.strip()
            if stripped:
                clean[key] = stripped
        elif isinstance(val, (list, tuple, set)):
            items = sorted({str(x).strip() for x in val if isinstance(x, str) and x.strip()})
            if items:
                clean[key] = items
        else:
            clean[key] = val
    return clean


def canonical_filters_json(filters: Optional[Dict[str, Any]]) -> str:
    return json.dumps(normalize_filters(filters), sort_keys=True)


class RAGCache:
    """Thread-safe two-tier LRU cache: query embeddings + sync-versioned answers."""

    def __init__(self, max_size: Optional[int] = None) -> None:
        self.max_size = max(1, C.CACHE_MAX_SIZE if max_size is None else max_size)
        self._lock = threading.Lock()
        self._embed_cache: "OrderedDict[Tuple[str, str], np.ndarray]" = OrderedDict()
        self._answer_cache: "OrderedDict[Tuple[str, str, int, int], Dict[str, Any]]" = (
            OrderedDict()
        )
        self.embed_hits = 0
        self.embed_misses = 0
        self.answer_hits = 0
        self.answer_misses = 0

    def _evict_if_needed(self, cache: "OrderedDict[Any, Any]") -> None:
        while len(cache) > self.max_size:
            cache.popitem(last=False)

    # Tier 1 — Query Embedding Cache (survives syncs)
    def get_embedding(self, query: str) -> Optional[np.ndarray]:
        key = (C.EMBED_MODEL, normalize_query(query))
        with self._lock:
            vec = self._embed_cache.get(key)
            if vec is None:
                self.embed_misses += 1
                return None
            self._embed_cache.move_to_end(key)
            self.embed_hits += 1
            return vec.copy()

    def set_embedding(self, query: str, vector: np.ndarray) -> None:
        key = (C.EMBED_MODEL, normalize_query(query))
        vec_copy = np.asarray(vector, dtype=np.float32).copy()
        with self._lock:
            if key in self._embed_cache:
                self._embed_cache.move_to_end(key)
            self._embed_cache[key] = vec_copy
            self._evict_if_needed(self._embed_cache)

    # Tier 2 — Sync-Versioned Answer Cache (auto-invalidated on sync_version bump)
    def get_answer(
        self,
        query: str,
        filters: Optional[Dict[str, Any]],
        top_k: int,
        sync_version: int,
    ) -> Optional[Dict[str, Any]]:
        key = (
            normalize_query(query),
            canonical_filters_json(filters),
            int(top_k),
            int(sync_version),
        )
        with self._lock:
            payload = self._answer_cache.get(key)
            if payload is None:
                self.answer_misses += 1
                return None
            self._answer_cache.move_to_end(key)
            self.answer_hits += 1
            result = copy.deepcopy(payload)
            result["cached"] = True
            return result

    def set_answer(
        self,
        query: str,
        filters: Optional[Dict[str, Any]],
        top_k: int,
        sync_version: int,
        payload: Dict[str, Any],
    ) -> None:
        key = (
            normalize_query(query),
            canonical_filters_json(filters),
            int(top_k),
            int(sync_version),
        )
        stored = copy.deepcopy(payload)
        stored["cached"] = False
        with self._lock:
            if key in self._answer_cache:
                self._answer_cache.move_to_end(key)
            self._answer_cache[key] = stored
            self._evict_if_needed(self._answer_cache)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            embed_total = self.embed_hits + self.embed_misses
            answer_total = self.answer_hits + self.answer_misses
            return {
                "max_size": self.max_size,
                "embed_size": len(self._embed_cache),
                "embed_hits": self.embed_hits,
                "embed_misses": self.embed_misses,
                "embed_hit_rate": round(self.embed_hits / embed_total, 4)
                if embed_total
                else 0.0,
                "answer_size": len(self._answer_cache),
                "answer_hits": self.answer_hits,
                "answer_misses": self.answer_misses,
                "answer_hit_rate": round(self.answer_hits / answer_total, 4)
                if answer_total
                else 0.0,
            }

    def clear(self) -> None:
        with self._lock:
            self._embed_cache.clear()
            self._answer_cache.clear()
            self.embed_hits = 0
            self.embed_misses = 0
            self.answer_hits = 0
            self.answer_misses = 0
