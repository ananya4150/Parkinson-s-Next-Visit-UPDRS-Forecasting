from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import requests
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
import torch
from transformers import AutoModel, AutoTokenizer

from rag_app.config import (
    EMBEDDING_MODEL_NAME,
    FEATURES_PATH,
    INDEX_CORPUS_DIR,
    LABELS_PATH,
    MASK_PATH,
    OFFICIAL_CHUNKS_PATH,
    OFFICIAL_EMBEDDINGS_META_PATH,
    OFFICIAL_EMBEDDINGS_PATH,
    OFFICIAL_SOURCE_MANIFEST,
    RAW_CORPUS_DIR,
    TARGET_STATS_PATH,
)


USER_AGENT = "llm-project-rag-builder/1.0"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def ensure_corpus_dirs() -> None:
    RAW_CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_CORPUS_DIR.mkdir(parents=True, exist_ok=True)


def clean_text(value: str) -> str:
    normalized = re.sub(r"\s+", " ", value).strip()
    return normalized


def split_into_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", clean_text(text))
    sentences = [part.strip() for part in parts if len(part.strip()) >= 40]
    return sentences


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 180) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return [chunk for chunk in chunks if chunk]


def extract_page_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag_name in ["script", "style", "nav", "footer", "header", "noscript", "svg", "form"]:
        for element in soup.find_all(tag_name):
            element.decompose()

    container = soup.find("main") or soup.find("article") or soup.body or soup
    blocks: list[str] = []
    for element in container.find_all(["h1", "h2", "h3", "p", "li"]):
        text = clean_text(element.get_text(" ", strip=True))
        if len(text) >= 40:
            blocks.append(text)

    return "\n\n".join(blocks)


def build_official_corpus(force: bool = False) -> list[dict[str, Any]]:
    ensure_corpus_dirs()
    if OFFICIAL_CHUNKS_PATH.exists() and not force:
        with OFFICIAL_CHUNKS_PATH.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    chunk_rows: list[dict[str, Any]] = []

    for source in OFFICIAL_SOURCE_MANIFEST:
        try:
            response = session.get(source["url"], timeout=30)
            response.raise_for_status()
        except requests.RequestException:
            continue

        page_text = extract_page_text(response.text)
        if not page_text:
            continue
        doc_text = f"{source['title']}\n{source['url']}\n\n{page_text}".strip()
        raw_path = RAW_CORPUS_DIR / f"{source['id']}.txt"
        raw_path.write_text(doc_text, encoding="utf-8")

        for chunk_index, chunk in enumerate(chunk_text(page_text)):
            chunk_rows.append(
                {
                    "source_id": source["id"],
                    "title": source["title"],
                    "url": source["url"],
                    "chunk_id": f"{source['id']}::{chunk_index}",
                    "text": chunk,
                }
            )

    if not chunk_rows:
        raise RuntimeError("No official corpus pages were downloaded successfully.")

    with OFFICIAL_CHUNKS_PATH.open("w", encoding="utf-8") as handle:
        json.dump(chunk_rows, handle, indent=2)

    return chunk_rows


@dataclass
class OfficialRetriever:
    rows: list[dict[str, Any]]
    embeddings: Any
    encoder: Any
    retrieval_backend: str

    def retrieve(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        encoded = self.encoder.encode([query])
        if self.retrieval_backend == "embeddings":
            query_vector = encoded[0]
            scores = self.embeddings @ query_vector
        else:
            scores = cosine_similarity(encoded, self.embeddings).reshape(-1)
        top_indices = np.argsort(scores)[::-1][:top_k]

        results: list[dict[str, Any]] = []
        for index in top_indices:
            row = self.rows[int(index)]
            support_sentences = self._extract_support_sentences(
                query=query,
                row=row,
                encoded_query=encoded,
                top_n=2,
            )
            results.append(
                {
                    **row,
                    "score": float(scores[index]),
                    "excerpt": row["text"][:320].strip(),
                    "support_sentences": support_sentences,
                }
            )
        return results

    def _extract_support_sentences(
        self,
        query: str,
        row: dict[str, Any],
        encoded_query: Any,
        top_n: int = 2,
    ) -> list[str]:
        sentences = split_into_sentences(row["text"])
        if not sentences:
            return []

        if self.retrieval_backend == "embeddings":
            query_vector = encoded_query[0]
            sentence_vectors = self.encoder.encode(sentences)
            sentence_scores = sentence_vectors @ query_vector
        else:
            query_vector = encoded_query
            sentence_vectors = self.encoder.encode(sentences)
            sentence_scores = cosine_similarity(query_vector, sentence_vectors).reshape(-1)

        top_indices = np.argsort(sentence_scores)[::-1][:top_n]
        chosen: list[str] = []
        for sentence_index in top_indices:
            sentence = sentences[int(sentence_index)]
            if sentence not in chosen:
                chosen.append(sentence)
        return chosen


@dataclass
class EmbeddingEncoder:
    tokenizer: Any
    model: Any
    device: torch.device

    def encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        batches: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            tokens = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            tokens = {key: value.to(self.device) for key, value in tokens.items()}
            with torch.no_grad():
                outputs = self.model(**tokens)
            embeddings = mean_pool(outputs.last_hidden_state, tokens["attention_mask"])
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            batches.append(embeddings.cpu().numpy().astype(np.float32))
        return np.vstack(batches)


@dataclass
class TfidfFallbackEncoder:
    vectorizer: TfidfVectorizer
    matrix: Any

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.vectorizer.transform(texts)


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


@lru_cache(maxsize=1)
def load_embedding_encoder(model_name: str = EMBEDDING_MODEL_NAME) -> EmbeddingEncoder:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    return EmbeddingEncoder(tokenizer=tokenizer, model=model, device=device)


def maybe_load_cached_embeddings(rows: list[dict[str, Any]], model_name: str) -> np.ndarray | None:
    if not OFFICIAL_EMBEDDINGS_PATH.exists() or not OFFICIAL_EMBEDDINGS_META_PATH.exists():
        return None
    try:
        metadata = json.loads(OFFICIAL_EMBEDDINGS_META_PATH.read_text(encoding="utf-8"))
        if metadata.get("model_name") != model_name:
            return None
        if metadata.get("chunk_ids") != [row["chunk_id"] for row in rows]:
            return None
        embeddings = np.load(OFFICIAL_EMBEDDINGS_PATH).astype(np.float32)
        if embeddings.shape[0] != len(rows):
            return None
        return embeddings
    except Exception:
        return None


def save_cached_embeddings(rows: list[dict[str, Any]], model_name: str, embeddings: np.ndarray) -> None:
    np.save(OFFICIAL_EMBEDDINGS_PATH, embeddings.astype(np.float32))
    OFFICIAL_EMBEDDINGS_META_PATH.write_text(
        json.dumps(
            {
                "model_name": model_name,
                "chunk_ids": [row["chunk_id"] for row in rows],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def build_tfidf_fallback_retriever(rows: list[dict[str, Any]]) -> OfficialRetriever:
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([row["text"] for row in rows])
    return OfficialRetriever(
        rows=rows,
        embeddings=matrix,
        encoder=TfidfFallbackEncoder(vectorizer=vectorizer, matrix=matrix),
        retrieval_backend="tfidf_fallback",
    )


@lru_cache(maxsize=1)
def load_official_retriever() -> OfficialRetriever:
    rows = build_official_corpus(force=False)
    try:
        encoder = load_embedding_encoder()
        embeddings = maybe_load_cached_embeddings(rows, EMBEDDING_MODEL_NAME)
        if embeddings is None:
            embeddings = encoder.encode([row["text"] for row in rows])
            save_cached_embeddings(rows, EMBEDDING_MODEL_NAME, embeddings)
        return OfficialRetriever(
            rows=rows,
            embeddings=embeddings,
            encoder=encoder,
            retrieval_backend="embeddings",
        )
    except Exception:
        return build_tfidf_fallback_retriever(rows)


@dataclass
class SimilarCaseRetriever:
    labels_original: np.ndarray
    raw_features: np.ndarray
    masks: np.ndarray
    nn: NearestNeighbors
    target_mean: float
    target_std: float
    total_indices: dict[str, int]

    def retrieve(self, query_matrix: np.ndarray, query_mask: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
        query_vector = np.concatenate(
            [(query_matrix * query_mask[:, None]).reshape(-1), query_mask.astype(np.float32)],
            axis=0,
        ).reshape(1, -1)
        distances, indices = self.nn.kneighbors(query_vector, n_neighbors=top_k)

        results: list[dict[str, Any]] = []
        for distance, index in zip(distances[0], indices[0], strict=False):
            case_mask = self.masks[index]
            case_features = self.raw_features[index]
            valid_rows = case_features[case_mask.astype(bool)]
            latest_row = valid_rows[-1] if len(valid_rows) else case_features[-1]
            part_totals = {
                name: float(latest_row[position])
                for name, position in self.total_indices.items()
            }
            results.append(
                {
                    "index": int(index),
                    "distance": float(distance),
                    "next_total_updrs": float(self.labels_original[index]),
                    "latest_part_totals": part_totals,
                    "visit_count": int(case_mask.sum()),
                }
            )
        return results


@lru_cache(maxsize=1)
def load_similar_case_retriever() -> SimilarCaseRetriever:
    x_scaled = np.load(FEATURES_PATH).astype(np.float32)
    y_scaled = np.load(LABELS_PATH).astype(np.float32)
    masks = np.load(MASK_PATH).astype(np.float32)

    target_stats = np.load(TARGET_STATS_PATH)
    target_mean = float(target_stats["mean"][0])
    target_std = float(target_stats["std"][0])
    labels_original = y_scaled * target_std + target_mean

    feature_stats = np.load(Path(FEATURES_PATH).parent / "feature_scaler_stats.npz", allow_pickle=True)
    feature_names = feature_stats["feature_names"].tolist()
    mean = feature_stats["mean"].astype(np.float32)
    std = feature_stats["std"].astype(np.float32)
    scale_mask = feature_stats["scale_mask"].astype(bool)

    raw_features = x_scaled.copy()
    raw_features[:, :, scale_mask] = raw_features[:, :, scale_mask] * std[scale_mask] + mean[scale_mask]

    vectors = np.concatenate(
        [(x_scaled * masks[:, :, None]).reshape(len(x_scaled), -1), masks.astype(np.float32)],
        axis=1,
    )
    nn = NearestNeighbors(metric="euclidean", algorithm="brute")
    nn.fit(vectors)

    total_indices = {
        total_name: feature_names.index(total_name)
        for total_name in ["NP1PTOT", "NP2PTOT", "NP3TOT", "NP4TOT"]
    }

    return SimilarCaseRetriever(
        labels_original=labels_original,
        raw_features=raw_features,
        masks=masks,
        nn=nn,
        target_mean=target_mean,
        target_std=target_std,
        total_indices=total_indices,
    )
