from __future__ import annotations

import math
import re
import threading
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from opensearchpy import OpenSearch, helpers

from api import config as C

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_EXACT_FILTER_KEYS: Tuple[str, ...] = ("folder", "file_name", "mime_type", "doc_id", "source")
_DENSE_WEIGHT = 0.75
_BM25_WEIGHT = 0.25


def _build_filter_clause(filters: Optional[Dict[str, Any]]) -> Tuple[Dict[str, Any], bool]:
    if not filters:
        return {}, False

    filter_terms: List[Dict[str, Any]] = []
    must_not_terms: List[Dict[str, Any]] = []

    for key in _EXACT_FILTER_KEYS:
        val = filters.get(key)
        if isinstance(val, str) and val:
            filter_terms.append({"term": {key: val}})

    folders = filters.get("folders")
    if folders:
        folder_list = [f for f in folders if isinstance(f, str)]
        if folder_list:
            filter_terms.append({"terms": {"folder": folder_list}})

    exclude_folders = filters.get("exclude_folders")
    if exclude_folders:
        excl_list = [f for f in exclude_folders if isinstance(f, str)]
        if excl_list:
            must_not_terms.append({"terms": {"folder": excl_list}})

    bool_clause: Dict[str, Any] = {}
    if filter_terms:
        bool_clause["filter"] = filter_terms
    if must_not_terms:
        bool_clause["must_not"] = must_not_terms

    return bool_clause, bool(bool_clause)


def _matches_filters(doc: Dict[str, Any], filters: Optional[Dict[str, Any]]) -> bool:
    if not filters:
        return True

    for key in _EXACT_FILTER_KEYS:
        val = filters.get(key)
        if isinstance(val, str) and val and doc.get(key) != val:
            return False

    folders = filters.get("folders")
    if folders:
        folder_set = {f for f in folders if isinstance(f, str)}
        if folder_set and doc.get("folder") not in folder_set:
            return False

    exclude_folders = filters.get("exclude_folders")
    if exclude_folders:
        excl_set = {f for f in exclude_folders if isinstance(f, str)}
        if excl_set and doc.get("folder") in excl_set:
            return False

    return True


def _fuse_candidates(
    docs_by_id: Dict[str, Dict[str, Any]],
    dense_scores: Dict[str, float],
    bm25_raw_scores: Dict[str, float],
    top_k: int,
) -> List[Dict[str, Any]]:
    max_bm25 = max(bm25_raw_scores.values()) if bm25_raw_scores else 0.0
    fused: List[Tuple[float, str, Dict[str, Any]]] = []

    for chunk_id, doc in docs_by_id.items():
        dense_score = float(dense_scores.get(chunk_id, 0.0))
        raw_bm25 = float(bm25_raw_scores.get(chunk_id, 0.0))
        bm25_norm = (raw_bm25 / max_bm25) if max_bm25 > 0.0 else 0.0
        hybrid_score = _DENSE_WEIGHT * dense_score + _BM25_WEIGHT * bm25_norm

        result = dict(doc)
        result.pop("embedding", None)
        result["score"] = round(hybrid_score, 4)
        result["dense_score"] = round(dense_score, 4)
        result["bm25_score"] = round(bm25_norm, 4)
        fused.append((hybrid_score, chunk_id, result))

    fused.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in fused[:top_k]]


class BaseVectorStore(ABC):
    @abstractmethod
    def ensure_index(self) -> None:
        """Create the backing index/collection if it does not already exist."""

    @abstractmethod
    def upsert_chunks(self, chunks: List[Dict[str, Any]], vectors: np.ndarray) -> int:
        """Insert or replace chunk records with their embedding vectors."""

    @abstractmethod
    def delete_by_doc_id(self, doc_id: str) -> int:
        """Delete all chunks belonging to doc_id and return number removed."""

    @abstractmethod
    def search(
        self,
        query_text: str,
        query_vector: np.ndarray,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Run metadata pre-filtered hybrid dense + lexical search."""

    @abstractmethod
    def count(self) -> int:
        """Return total number of stored chunks."""

    @abstractmethod
    def health(self) -> Dict[str, Any]:
        """Return backend health summary dictionary."""


class OpenSearchStore(BaseVectorStore):
    """OpenSearch Lucene HNSW k-NN + BM25 hybrid store with metadata pre-filtering."""

    def __init__(self, url: str, index_name: str, dim: int) -> None:
        self.url = url.rstrip("/")
        self.index_name = index_name
        self.dim = dim
        self.client = OpenSearch(
            hosts=[self.url],
            use_ssl=self.url.startswith("https"),
            verify_certs=False,
        )

    def ensure_index(self) -> None:
        if self.client.indices.exists(index=self.index_name):
            return
        body = {
            "settings": {
                "index": {
                    "knn": True,
                    "number_of_shards": 1,
                    "number_of_replicas": 0,
                }
            },
            "mappings": {
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "chunk_index": {"type": "integer"},
                    "doc_id": {"type": "keyword"},
                    "file_name": {"type": "keyword"},
                    "folder": {"type": "keyword"},
                    "mime_type": {"type": "keyword"},
                    "modified_time": {"type": "keyword"},
                    "content_hash": {"type": "keyword"},
                    "source": {"type": "keyword"},
                    "text": {"type": "text"},
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": self.dim,
                        "method": {
                            "name": "hnsw",
                            "space_type": "cosinesimil",
                            "engine": "lucene",
                        },
                    },
                }
            },
        }
        self.client.indices.create(index=self.index_name, body=body)

    def upsert_chunks(self, chunks: List[Dict[str, Any]], vectors: np.ndarray) -> int:
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match vector count ({len(vectors)})"
            )
        if not chunks:
            return 0

        self.ensure_index()
        arr = np.asarray(vectors, dtype=np.float32)
        actions: List[Dict[str, Any]] = []
        for chunk, vec in zip(chunks, arr):
            source_doc = dict(chunk)
            source_doc["embedding"] = vec.tolist()
            actions.append(
                {
                    "_index": self.index_name,
                    "_id": chunk["chunk_id"],
                    "_source": source_doc,
                }
            )
        helpers.bulk(self.client, actions)
        self.client.indices.refresh(index=self.index_name)
        return len(chunks)

    def delete_by_doc_id(self, doc_id: str) -> int:
        if not self.client.indices.exists(index=self.index_name):
            return 0
        resp = self.client.delete_by_query(
            index=self.index_name,
            body={"query": {"term": {"doc_id": doc_id}}},
            refresh=True,
            conflicts="proceed",
        )
        return int(resp.get("deleted", 0))

    def search(
        self,
        query_text: str,
        query_vector: np.ndarray,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        if top_k <= 0:
            return []

        self.ensure_index()
        candidate_k = max(top_k * 3, 15)
        bool_filter, has_filter = _build_filter_clause(filters)

        qvec = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        knn_clause: Dict[str, Any] = {
            "vector": qvec.tolist(),
            "k": candidate_k,
        }
        if has_filter:
            knn_clause["filter"] = {"bool": bool_filter}

        knn_body = {
            "size": candidate_k,
            "_source": {"excludes": ["embedding"]},
            "query": {"knn": {"embedding": knn_clause}},
        }
        knn_resp = self.client.search(index=self.index_name, body=knn_body)

        docs_by_id: Dict[str, Dict[str, Any]] = {}
        dense_scores: Dict[str, float] = {}
        for hit in knn_resp.get("hits", {}).get("hits", []):
            src = dict(hit.get("_source", {}))
            cid = src.get("chunk_id") or hit.get("_id")
            if not cid:
                continue
            src.setdefault("chunk_id", cid)
            hit_score = float(hit.get("_score") or 0.0)
            # Lucene cosinesimil maps cos in [-1, 1] -> (1 + cos) / 2 in [0, 1].
            dense_score = max(0.0, min(1.0, 2.0 * hit_score - 1.0))
            docs_by_id[cid] = src
            dense_scores[cid] = dense_score

        bm25_raw_scores: Dict[str, float] = {}
        if query_text and query_text.strip():
            bm25_bool: Dict[str, Any] = {
                "must": [{"match": {"text": {"query": query_text}}}],
            }
            if "filter" in bool_filter:
                bm25_bool["filter"] = bool_filter["filter"]
            if "must_not" in bool_filter:
                bm25_bool["must_not"] = bool_filter["must_not"]

            bm25_body = {
                "size": candidate_k,
                "_source": {"excludes": ["embedding"]},
                "query": {"bool": bm25_bool},
            }
            bm25_resp = self.client.search(index=self.index_name, body=bm25_body)
            for hit in bm25_resp.get("hits", {}).get("hits", []):
                src = dict(hit.get("_source", {}))
                cid = src.get("chunk_id") or hit.get("_id")
                if not cid:
                    continue
                src.setdefault("chunk_id", cid)
                docs_by_id.setdefault(cid, src)
                bm25_raw_scores[cid] = float(hit.get("_score") or 0.0)

        return _fuse_candidates(docs_by_id, dense_scores, bm25_raw_scores, top_k)

    def count(self) -> int:
        if not self.client.indices.exists(index=self.index_name):
            return 0
        resp = self.client.count(index=self.index_name)
        return int(resp.get("count", 0))

    def health(self) -> Dict[str, Any]:
        try:
            cluster = self.client.cluster.health()
            return {
                "backend": "opensearch",
                "status": cluster.get("status", "unknown"),
                "url": self.url,
                "index": self.index_name,
                "doc_count": self.count(),
            }
        except Exception as exc:
            return {
                "backend": "opensearch",
                "status": "unreachable",
                "url": self.url,
                "index": self.index_name,
                "error": str(exc),
            }


class InMemoryVectorStore(BaseVectorStore):
    """Thread-safe in-memory store with parity pre-filtering and hybrid fusion."""

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim
        self._lock = threading.Lock()
        self._docs: Dict[str, Dict[str, Any]] = {}
        self._vectors: Dict[str, np.ndarray] = {}

    def ensure_index(self) -> None:
        return None

    def upsert_chunks(self, chunks: List[Dict[str, Any]], vectors: np.ndarray) -> int:
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match vector count ({len(vectors)})"
            )
        if not chunks:
            return 0

        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D vector matrix, got shape {arr.shape}")

        with self._lock:
            for chunk, vec in zip(chunks, arr):
                cid = chunk["chunk_id"]
                doc_copy = dict(chunk)
                doc_copy.pop("embedding", None)
                v = np.asarray(vec, dtype=np.float32).reshape(-1)
                norm = float(np.linalg.norm(v))
                if norm > 0.0:
                    v = v / norm
                self._docs[cid] = doc_copy
                self._vectors[cid] = v
        return len(chunks)

    def delete_by_doc_id(self, doc_id: str) -> int:
        with self._lock:
            to_delete = [
                cid for cid, doc in self._docs.items() if doc.get("doc_id") == doc_id
            ]
            for cid in to_delete:
                self._docs.pop(cid, None)
                self._vectors.pop(cid, None)
            return len(to_delete)

    def _bm25_scores(
        self, query_text: str, eligible_docs: List[Tuple[str, Dict[str, Any]]]
    ) -> Dict[str, float]:
        query_terms = _TOKEN_RE.findall((query_text or "").lower())
        if not query_terms or not eligible_docs:
            return {}

        n_docs = len(eligible_docs)
        doc_tokens: List[Tuple[str, Counter, int]] = []
        df: Counter = Counter()
        total_len = 0

        for cid, doc in eligible_docs:
            tokens = _TOKEN_RE.findall((doc.get("text") or "").lower())
            tf = Counter(tokens)
            dl = len(tokens)
            total_len += dl
            doc_tokens.append((cid, tf, dl))
            for term in tf:
                df[term] += 1

        avg_dl = (total_len / n_docs) if n_docs > 0 else 1.0
        if avg_dl <= 0.0:
            avg_dl = 1.0
        k1 = 1.5
        b = 0.75
        unique_q = list(dict.fromkeys(query_terms))

        scores: Dict[str, float] = {}
        for cid, tf, dl in doc_tokens:
            score = 0.0
            for term in unique_q:
                freq = tf.get(term, 0)
                if freq <= 0:
                    continue
                term_df = df.get(term, 0)
                idf = math.log((n_docs - term_df + 0.5) / (term_df + 0.5) + 1.0)
                denom = freq + k1 * (1.0 - b + b * (dl / avg_dl))
                score += idf * ((freq * (k1 + 1.0)) / denom)
            if score > 0.0:
                scores[cid] = score
        return scores

    def search(
        self,
        query_text: str,
        query_vector: np.ndarray,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        if top_k <= 0:
            return []

        with self._lock:
            eligible = [
                (cid, doc)
                for cid, doc in self._docs.items()
                if _matches_filters(doc, filters)
            ]
            if not eligible:
                return []

            cids = [cid for cid, _ in eligible]
            mat = np.stack([self._vectors[cid] for cid in cids], axis=0).astype(np.float32)

        qvec = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        qnorm = float(np.linalg.norm(qvec))
        if qnorm > 0.0:
            qvec = qvec / qnorm

        # Apple Silicon Accelerate BLAS-safe cosine similarity (avoid `@`).
        cosines = np.sum(mat * qvec, axis=1)
        candidate_k = max(top_k * 3, 15)

        dense_ranked = sorted(
            ((cids[i], max(0.0, min(1.0, float(cosines[i])))) for i in range(len(cids))),
            key=lambda item: (-item[1], item[0]),
        )[:candidate_k]

        bm25_all = self._bm25_scores(query_text, eligible)
        bm25_ranked = sorted(
            bm25_all.items(),
            key=lambda item: (-item[1], item[0]),
        )[:candidate_k]

        eligible_map = dict(eligible)
        docs_by_id: Dict[str, Dict[str, Any]] = {}
        dense_scores: Dict[str, float] = {}
        bm25_raw_scores: Dict[str, float] = {}

        for cid, dscore in dense_ranked:
            docs_by_id[cid] = eligible_map[cid]
            dense_scores[cid] = dscore
        for cid, bscore in bm25_ranked:
            docs_by_id.setdefault(cid, eligible_map[cid])
            bm25_raw_scores[cid] = bscore

        return _fuse_candidates(docs_by_id, dense_scores, bm25_raw_scores, top_k)

    def count(self) -> int:
        with self._lock:
            return len(self._docs)

    def health(self) -> Dict[str, Any]:
        return {
            "backend": "memory",
            "status": "ok",
            "index": "memory",
            "doc_count": self.count(),
        }


def get_vector_store() -> BaseVectorStore:
    """Return InMemoryVectorStore when USE_MEMORY_STORE=1, else OpenSearchStore."""
    if C.USE_MEMORY_STORE:
        return InMemoryVectorStore(dim=C.EMBED_DIM)
    return OpenSearchStore(
        url=C.OPENSEARCH_URL,
        index_name=C.OPENSEARCH_INDEX,
        dim=C.EMBED_DIM,
    )
