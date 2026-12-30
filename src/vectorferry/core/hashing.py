"""A stable per-record checksum, the same whichever DB the record came from.

Vectors are hashed as little-endian float32 so a float64 round-trip through one DB
and float32 storage in another still match. Metadata is hashed as canonical JSON
(sorted keys, no whitespace) so key order never matters.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import xxhash

from .model import Record

_SEP = b"\x1f"


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def record_hash(record: Record) -> int:
    """Signed 64-bit hash, so it fits a Postgres bigint."""
    h = xxhash.xxh64()
    h.update(record.id.encode())
    h.update(_SEP)
    h.update(np.asarray(record.vector, dtype="<f4").tobytes())
    h.update(_SEP)
    h.update(canonical_json(record.metadata or {}))
    h.update(_SEP)
    if record.document is not None:
        h.update(b"\x01")
        h.update(record.document.encode())
    else:
        h.update(b"\x00")
    unsigned = h.intdigest()
    return unsigned - (1 << 64) if unsigned >= (1 << 63) else unsigned


# -- two-part checksum ------------------------------------------------------------------------
# A store that keeps vectors normalized (Chroma with cosine) hands them back up to one float32
# step away from what was written, so a checksum that includes the vector cannot be compared
# across two stores. These two can: the content part exactly, the vector part by value.

#: Relative difference still counted as the same vector: three float32 steps.
VECTOR_RTOL = 3e-7


def strip_nul(value: Any) -> Any:
    """Postgres text and jsonb cannot hold NUL bytes. Compare and store text without them."""
    if isinstance(value, str):
        return value.replace("\x00", "") if "\x00" in value else value
    if isinstance(value, dict):
        return {strip_nul(k): strip_nul(v) for k, v in value.items()}
    return value


def content_hash(record_id: str, document: str | None, metadata: dict[str, Any] | None) -> bytes:
    """SHA-256 of id, metadata and document on NUL-free text. Missing metadata equals empty."""
    h = hashlib.sha256()
    h.update(strip_nul(record_id).encode())
    h.update(_SEP)
    h.update(canonical_json(strip_nul(metadata) or {}))
    h.update(_SEP)
    h.update(b"\x00" if document is None else b"\x01" + strip_nul(document).encode())
    return h.digest()


def vector_hash(vector: Any) -> bytes:
    """SHA-256 of the little-endian float32 bytes."""
    return hashlib.sha256(np.asarray(vector, dtype="<f4").tobytes()).digest()


def same_vector(a: Any, b: Any) -> bool:
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=VECTOR_RTOL, atol=0.0))


def same_record(a: Record, b: Record) -> bool:
    """The rule `verify` and `sync` use to call two copies of a record equal."""
    return content_hash(a.id, a.document, a.metadata) == content_hash(
        b.id, b.document, b.metadata
    ) and same_vector(a.vector, b.vector)
