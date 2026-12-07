"""RIAWELC weld radiographs: image-level labels, four Italian folder names.

The dataset's own README names the classes lack of penetration / porosity /
cracks / no defect, but the folder names are Difetto1/2/4 and NoDifetto and no
public document says which Difetto is which. So the classes stay `difetto1`,
`difetto2`, `difetto4` in the taxonomy: a guess would be indistinguishable from a
fact three chapters later.

Structure: `DB - Copy/{training,validation,testing}/{Difetto*,NoDifetto}/*.png`.
"""

from __future__ import annotations

from pathlib import Path

from qif.adapters.base import IMAGE_SUFFIXES, Adapter
from qif.schema import Sample

SPLIT_DIRS = {"training": "train", "validation": "valid", "testing": "test"}
NEGATIVE_DIR = "nodifetto"


class WeldFolders(Adapter):
    name = "weld_folders"
    kind = "image_level"

    def _scan(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        n_other = 0
        for src, split in SPLIT_DIRS.items():
            base = self.root / "DB - Copy" / src
            if not base.is_dir():
                continue
            keys: list[str] = []
            for d in sorted(p for p in base.iterdir() if p.is_dir()):
                name = d.name.lower()
                if name == NEGATIVE_DIR:
                    label = None
                elif name.startswith("difetto"):
                    label = name
                else:
                    n_other += 1
                    continue
                for f in sorted(d.iterdir()):
                    if f.suffix.lower() in IMAGE_SUFFIXES:
                        keys.append(f"{split}/{d.name}/{f.stem}")
            out[split] = keys
        self.skipped = {"unknown_folders": n_other}
        return out

    def path_of(self, key: str) -> Path:
        split, folder, stem = key.split("/", 2)
        src = {v: k for k, v in SPLIT_DIRS.items()}[split]
        base = self.root / "DB - Copy" / src / folder
        for suf in IMAGE_SUFFIXES:
            p = base / f"{stem}{suf}"
            if p.exists():
                return p
        raise FileNotFoundError(f"image for {key} not found under {base}")

    def _build(self, key: str) -> Sample:
        _, folder, _ = key.split("/", 2)
        ref = self._image_ref(self.path_of(key))
        label = None if folder.lower() == NEGATIVE_DIR else folder.lower()
        return Sample(key=key, image=ref, kind="image_level", label=label,
                      meta={"split": key.split("/", 1)[0], "folder": folder})
