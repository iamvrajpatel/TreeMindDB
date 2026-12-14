from __future__ import annotations
import os
from pathlib import Path
from collections.abc import Sequence
import numpy as np

class BinaryVectorStore:
    def __init__(self, root: str): self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)
    def _path(self, collection_id: str) -> Path: return self.root / f"{collection_id}.vectors"
    def append(self, collection_id: str, vectors: np.ndarray) -> list[int]:
        path = self._path(collection_id)
        offsets = list(range(path.stat().st_size // 4 if path.exists() else 0, (path.stat().st_size // 4 if path.exists() else 0) + vectors.size, vectors.shape[1]))
        staging = path.with_suffix(".staging")
        with staging.open("wb") as f:
            vectors.astype(np.float32).tofile(f); f.flush()
        with path.open("ab") as target, staging.open("rb") as source:
            target.write(source.read()); target.flush()
        staging.unlink(missing_ok=True)
        return offsets
    def read(self, collection_id: str, offsets: Sequence[int], dimension: int) -> np.ndarray:
        if not offsets: return np.empty((0, dimension), dtype=np.float32)
        data = np.memmap(self._path(collection_id), dtype=np.float32, mode="r")
        return np.vstack([np.array(data[o:o + dimension]) for o in offsets])

    def stage_rewrite(self, collection_id: str, vectors: np.ndarray) -> "StagedVectorRewrite":
        path = self._path(collection_id)
        staged_path = path.with_suffix(".rebuild")
        with staged_path.open("wb") as target:
            vectors.astype(np.float32).tofile(target)
            target.flush()
            os.fsync(target.fileno())
        offsets = list(range(0, vectors.size, vectors.shape[1])) if len(vectors) else []
        return StagedVectorRewrite(path, staged_path, offsets)


class StagedVectorRewrite:
    """Allows a database update to roll back a preceding atomic vector-file swap."""

    def __init__(self, path: Path, staged_path: Path, offsets: list[int]):
        self.path = path
        self.staged_path = staged_path
        self.backup_path = path.with_suffix(".backup")
        self.offsets = offsets
        self.committed = False
        self.had_original = False

    def commit(self) -> list[int]:
        self.had_original = self.path.exists()
        if self.had_original:
            os.replace(self.path, self.backup_path)
        os.replace(self.staged_path, self.path)
        self.committed = True
        return self.offsets

    def finalize(self) -> None:
        self.backup_path.unlink(missing_ok=True)

    def rollback(self) -> None:
        self.staged_path.unlink(missing_ok=True)
        if self.committed:
            self.path.unlink(missing_ok=True)
            if self.had_original and self.backup_path.exists():
                os.replace(self.backup_path, self.path)
