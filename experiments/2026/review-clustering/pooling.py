"""Review-only pooling baselines, independent of SQLite and embedding models."""

import numpy as np


def validate_chunks(chunks: np.ndarray, offsets: np.ndarray) -> None:
    if chunks.dtype != np.float32 or chunks.ndim != 2 or 0 in chunks.shape:
        raise ValueError("Review chunks must be a nonempty float32 (chunks, dimensions) array")
    if not np.isfinite(chunks).all():
        raise ValueError("Review chunks contain non-finite values")
    if (offsets.ndim != 1 or offsets.dtype != np.int64 or len(offsets) < 2
            or offsets[0] != 0 or offsets[-1] != len(chunks) or np.any(np.diff(offsets) <= 0)):
        raise ValueError("Review offsets must be int64, start at zero, strictly increase, and cover all chunks")


def normalize(vector: np.ndarray, label: str) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError(f"{label}: cannot normalize a zero or non-finite mean")
    return vector / norm


def chunk_mean(chunks: np.ndarray) -> np.ndarray:
    """Existing map weighting: every chunk contributes equally; normalize once."""
    return normalize(chunks.mean(axis=0, dtype=np.float64), "Chunk mean").astype(np.float32)


def equal_review_mean(chunks: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Mean chunks per review, normalize each review, then mean and normalize."""
    total = np.zeros(chunks.shape[1], dtype=np.float64)
    for index, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        mean = chunks[start:end].mean(axis=0, dtype=np.float64)
        total += normalize(mean, f"Review index {index}")
    return normalize(total / (len(offsets) - 1), "Equal-review mean").astype(np.float32)
