"""Adapter protocol: the only place a dataset's shape is allowed to be known.

An adapter answers three questions and nothing else:

* which keys exist, per split
* give me the sample for this key
* what is the content hash of this dataset

Everything a dataset gets wrong - missing labels, orphan labels, two different
image sizes in one split, Italian directory names - is normalised here and
recorded in `meta['skipped']` rather than silently dropped. A framework that
quietly skips 3 images cannot later explain why its recall is off by 0.8%.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator

from qif.schema import ImageRef, Sample
from qif.taxonomy import Taxonomy

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class Adapter(ABC):
    """Base class; subclasses set `name`, `kind`, `root` and implement `_build`."""

    name: str = ""
    kind: str = ""

    def __init__(self, root: str | Path, tax: Taxonomy) -> None:
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"dataset root not found: {self.root}")
        self.tax = tax
        tax.check_kind(self.kind)
        self._splits: dict[str, list[str]] | None = None
        self._cache: dict[str, Sample] = {}
        self.skipped: dict[str, int] = {}

    # -- protocol ---------------------------------------------------------
    @abstractmethod
    def _scan(self) -> dict[str, list[str]]:
        """Return {split: [key, ...]}; also fill `self.skipped`."""

    @abstractmethod
    def _build(self, key: str) -> Sample:
        """Load one sample."""

    def splits(self) -> dict[str, list[str]]:
        if self._splits is None:
            self._splits = self._scan()
        return self._splits

    def keys(self) -> Iterator[tuple[str, str]]:
        for split, ks in self.splits().items():
            for k in ks:
                yield split, k

    def sample(self, key: str) -> Sample:
        s = self._cache.get(key)
        if s is None:
            s = self._build(key)
            s.check_classes(self.tax.classes)
            self._cache[key] = s
        return s

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _image_ref(path: Path) -> ImageRef:
        from PIL import Image

        with Image.open(path) as im:
            w, h = im.size
        return ImageRef(path=path, width=w, height=h)

    def manifest(self, hash_files: bool = True) -> dict:
        """Content manifest for the evidence bundle.

        The hash covers relative path + byte size (+ file hash when asked), sorted,
        so it changes when a file is swapped even if the count stays the same -
        which is exactly the failure mode a count-only manifest hides.
        """
        splits = self.splits()
        total = sum(len(v) for v in splits.values())
        h = hashlib.sha256()
        nbytes = 0
        for split in sorted(splits):
            for key in sorted(splits[split]):
                p = self.path_of(key)
                size = p.stat().st_size
                nbytes += size
                h.update(f"{split}/{key}:{size}".encode())
                if hash_files:
                    h.update(bytes.fromhex(self._file_sha(p)))
        return {
            "adapter": self.name,
            "kind": self.kind,
            "domain": self.tax.domain,
            "root": str(self.root),
            "n_files": total,
            "n_bytes": nbytes,
            "sha": h.hexdigest(),
            "splits": {k: len(v) for k, v in sorted(splits.items())},
            "skipped": dict(sorted(self.skipped.items())),
        }

    def _file_sha(self, p: Path) -> str:
        from qif.schema import file_sha256

        return file_sha256(p)

    @abstractmethod
    def path_of(self, key: str) -> Path:
        """Path of the image of this key (used by manifest and tests)."""

    def counts(self) -> dict[str, dict[str, int]]:
        """Per-split positive/negative counts, computed lazily from samples."""
        out: dict[str, dict[str, int]] = {}
        for split, ks in self.splits().items():
            pos = sum(0 if self.sample(k).is_negative else 1 for k in ks)
            out[split] = {"n": len(ks), "positive": pos, "negative": len(ks) - pos}
        return out
