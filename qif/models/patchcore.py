"""PatchCore, as a bank you can save, load and audit.

Moved from `labs/12-anomaly-detection/lab12_anomaly.py` and generalised. The lab
is 76 lines of top-level script with the image size, the patch size and the
coreset ratio written into module constants; a framework needs the same idea with
those as arguments, a bank that survives a process boundary, and provenance
decent enough to answer "which normal images built this".

Two things are deliberately *not* here:

* The threshold. `qif.operating` decides it, from measured alternatives, and
  writes the comparison into the bundle. A model that picks its own cut is a
  model that chose without showing what it beat.
* The defect decision. This module answers "how far is this patch from normal",
  per patch and per image. Whether that distance means scrap is a policy.

The feature is the lab's: subtract the local mean (kills the illumination ramp),
average into a `patch x patch` block, then L2-normalise, so distance is a cosine
distance on high-passed texture and not on brightness. Dim light, same bank.

Coreset: the lab drew a random 8% because 40 synthetic images produce a bank that
is already small. Here `kcenter` is the default because on real data the random
draw keeps near-duplicates and drops the rare-but-normal patch - the one you most
need. `random` stays available so the two can be compared rather than assumed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

BANK_SCHEMA = "qif/patchcore-bank@1"


def to_gray(image: np.ndarray) -> np.ndarray:
    """Any 2-D or 3-channel array to float32 grey in [0, 1].

    16-bit X-ray frames keep their scale: dividing by 65535 after subtracting the
    local mean is what the pipeline does anyway, and clipping a 12-bit frame into
    8 bits first would throw away the contrast the feature exists to measure.
    """
    a = np.asarray(image)
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY if a.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
    if a.dtype.kind == "f" and a.size and a.max() <= 1.0:
        return a.astype(np.float32)          # already normalised; do not divide twice
    a = a.astype(np.float32)
    peak = 65535.0 if a.max() > 255.0 else 255.0
    return a / peak


@dataclass
class PatchCore:
    """Patch-level memory bank with a cosine nearest-neighbour score."""

    patch: int = 5
    stride: int = 4
    local_avg: int = 31
    coreset: float = 0.01
    coreset_method: str = "kcenter"
    knn: int = 1
    top_frac: float = 0.01
    seed: int = 0
    bank: np.ndarray | None = None
    provenance: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- features

    def features(self, image: np.ndarray) -> np.ndarray:
        """(n_positions, patch*patch) unit vectors, row-major over the grid.

        Positions are the *top-left corner* of each patch, on a grid with step
        `stride`. Two images of the same size produce the same count, which is
        what lets a bank from one image be compared against another.
        """
        x = to_gray(image)
        x = x - cv2.blur(x, (self.local_avg, self.local_avg))
        x = cv2.blur(x, (self.patch, self.patch))
        n = (x.shape[0] - self.patch + 1) // self.stride
        m = (x.shape[1] - self.patch + 1) // self.stride
        if n < 1 or m < 1:
            raise ValueError(f"image {x.shape} too small for patch={self.patch}, stride={self.stride}")
        offsets = [x[i:i + n * self.stride:self.stride, j:j + m * self.stride:self.stride]
                   for i in range(self.patch) for j in range(self.patch)]
        v = np.stack(offsets, axis=-1).reshape(n * m, self.patch * self.patch)
        norm = np.linalg.norm(v, axis=1, keepdims=True)
        # A patch with no texture left after the local mean is subtracted has norm 0.
        # Normalising it yields the zero vector, and the zero vector is at distance
        # sqrt(2) from itself - so a normal flat region would read as maximally
        # abnormal, and every X-ray has flat regions. Map it to the all-ones unit
        # vector instead: high-passed patches sum to ~0, so that direction is
        # orthogonal to every real texture (flat vs flat = 0, flat vs texture = 1.41).
        flat = norm < 1e-6
        v = np.where(flat, 1.0 / np.sqrt(self.patch * self.patch), v / (norm + 1e-6))
        return v.astype(np.float32)

    # -------------------------------------------------------------------- bank

    def fit(self, images: Iterable[np.ndarray]) -> "PatchCore":
        """Build the bank from normal images only. Duplicates are kept: a texture
        that occurs twice is twice as normal, and the coreset decides what to drop."""
        feats = []
        shapes = []
        n_img = 0
        for im in images:
            f = self.features(im)
            feats.append(f)
            shapes.append(np.asarray(im).shape[:2])
            n_img += 1
        if not feats:
            raise ValueError("fit() needs at least one normal image")
        allf = np.concatenate(feats, axis=0)
        keep = self._select(allf)
        self.bank = allf[keep]
        self.provenance = {
            "n_images": n_img, "n_positions": int(len(allf)), "n_bank": int(len(self.bank)),
            "image_shapes": sorted({f"{h}x{w}" for h, w in shapes}),
            "feature": {"patch": self.patch, "stride": self.stride, "local_avg": self.local_avg},
            "coreset": {"method": self.coreset_method, "ratio": self.coreset,
                        "seed": self.seed, "kept_ratio": round(len(self.bank) / max(1, len(allf)), 6)},
        }
        return self

    def _select(self, feats: np.ndarray) -> np.ndarray:
        n = len(feats)
        # floor, not round: the lab took int(ratio * n), and a test that says "this
        # module reproduces the lab" has to draw the same sample, not a sample one
        # patch larger.
        k = min(n, max(1, int(self.coreset * n)))
        if k >= n:
            return np.arange(n)
        if self.coreset_method == "random":
            rng = np.random.default_rng(self.seed)
            return np.sort(rng.choice(n, k, replace=False))
        if self.coreset_method != "kcenter":
            raise ValueError(f"unknown coreset method {self.coreset_method!r}")
        return self._kcenter(feats, k)

    def _kcenter(self, feats: np.ndarray, k: int) -> np.ndarray:
        """Greedy k-center: start at a seeded point, then repeatedly add the patch
        furthest from everything chosen so far. O(n*k) distances, one vector at a
        time, which is why the bank is built once and saved."""
        rng = np.random.default_rng(self.seed)
        chosen = [int(rng.integers(len(feats)))]
        d = self._dist_to(feats, feats[chosen[0]])
        while len(chosen) < k:
            i = int(np.argmax(d))
            if d[i] <= 0:
                break
            chosen.append(i)
            np.minimum(d, self._dist_to(feats, feats[i]), out=d)
        return np.sort(np.array(chosen))

    @staticmethod
    def _dist_to(feats: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """Euclidean distance between unit vectors: sqrt(2 - 2 a.b).

        The lab measured Euclidean distance, and the numbers in the book (0.151 for
        a 35% broken cord, 0.093 for the normal median) are on that scale. Cosine
        distance is the same ordering one square root away, which is why this is not
        a free choice: a framework that reports 0.004 where the chapter says 0.151
        makes the two look like different methods.
        """
        return np.sqrt(np.clip(2.0 - 2.0 * (feats @ ref), 0.0, 4.0))

    # ------------------------------------------------------------------ scores

    def patch_scores(self, image: np.ndarray) -> np.ndarray:
        """Per-position distance to the nearest bank entry (mean of the `knn`
        nearest when knn > 1). Shape (n_positions,), row-major over the grid."""
        if self.bank is None:
            raise RuntimeError("bank is empty: call fit() or load() first")
        f = self.features(image)
        if self.knn <= 1:
            d = self._dist_to(f, self.bank[0])
            for ref in self.bank[1:]:
                np.minimum(d, self._dist_to(f, ref), out=d)
            return d
        # True k nearest, not "the first k bank entries": PatchCore's k>1 setting
        # averages the k closest samples, and a bank ordered by construction makes
        # the first k arbitrary. Keep a running k-smallest instead.
        top = np.full((len(f), self.knn), np.inf, np.float32)
        for ref in self.bank:
            np.minimum(top[:, -1], self._dist_to(f, ref), out=top[:, -1])
            top.sort(axis=1)
        return top.mean(1)

    def score(self, image: np.ndarray) -> float:
        """Image score: mean of the top `top_frac` patch distances.

        Not the max. One hot pixel sets the max, and a single hot pixel is the most
        common false alarm on a real detector; averaging the top one percent still
        needs a region to be wrong before the number moves.
        """
        d = self.patch_scores(image)
        k = max(1, int(len(d) * self.top_frac))
        return float(np.sort(d)[-k:].mean())

    def score_map(self, image: np.ndarray) -> np.ndarray:
        """Distances laid back out as the grid they came from, for a heatmap."""
        d = self.patch_scores(image)
        n = (to_gray(image).shape[0] - self.patch + 1) // self.stride
        return d.reshape(n, -1)

    # -------------------------------------------------------------------- disk

    def save(self, path: str | Path) -> Path:
        if self.bank is None:
            raise RuntimeError("nothing to save: bank is empty")
        p = Path(path)
        if p.suffix != ".npz":
            p = p.with_suffix(".npz")          # numpy appends .npz itself, silently
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p, schema=np.array(BANK_SCHEMA), bank=self.bank,
            params=np.array([self.patch, self.stride, self.local_avg, self.knn,
                             self.top_frac], np.float64),
            coreset=np.array([self.coreset]), method=np.array(self.coreset_method),
            provenance=np.array(_dump(self.provenance)),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> "PatchCore":
        with np.load(Path(path), allow_pickle=False) as z:
            if str(z["schema"]) != BANK_SCHEMA:
                raise ValueError(f"{path}: bank schema {z['schema']}, expected {BANK_SCHEMA}")
            patch, stride, local_avg, knn, top_frac = (float(v) for v in z["params"])
            m = cls(patch=int(patch), stride=int(stride), local_avg=int(local_avg),
                    knn=int(knn), top_frac=top_frac, coreset=float(z["coreset"][0]),
                    coreset_method=str(z["method"]))
            m.bank = z["bank"]
            m.provenance = _load(str(z["provenance"]))
            return m


def _dump(d: dict) -> str:
    import json
    return json.dumps(d, ensure_ascii=False, sort_keys=True)


def _load(s: str) -> dict:
    import json
    return json.loads(s) if s else {}


def scores_for(model: PatchCore, images: Sequence[np.ndarray]) -> np.ndarray:
    """Convenience for callers that already have arrays (tests, notebooks)."""
    return np.array([model.score(im) for im in images], dtype=np.float64)
