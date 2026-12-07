"""Check-item taxonomy: what this domain looks for, in terms the framework knows.

The book groups tyre defects into A/B/C (texture anomaly / geometry / layer
structure). That grouping is not tyre-specific - every workpiece has "find
something", "measure something", "judge a structure". So the framework keeps the
three *types* and pushes the names into YAML:

    type: box        -> find something      (A in the book; weld LP/PO/CR too)
    type: measure    -> measure something   (B; cord angle, weld bead width)
    type: structure  -> judge something     (C; missing layer, lack of fusion)

`label_granularity` is deliberately separate from `type`. Weld discontinuities are
"find something" in intent but the public dataset only labels them per image -
type and label resolution are two different facts, and collapsing them forces one
of the two to lie.

Class ids from a dataset (0..3 in YOLO txt) must be mapped here, not in code:
`id_map` in the YAML is the only place that knows "0 means open".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping

import yaml

TYPES: tuple[str, ...] = ("box", "measure", "structure")
GRANULARITIES: tuple[str, ...] = ("instance", "image", "pixel")

# 哪种标签粒度可以承载哪种 Sample.kind —— 两边对不上就是配置写错了
KIND_OF_GRANULARITY = {"instance": "boxes", "image": "image_level", "pixel": "mask"}

DEFAULT_GRANULARITY = {"box": "instance", "measure": "instance", "structure": "image"}


class TaxonomyError(ValueError):
    """The taxonomy file is wrong, or a dataset disagrees with it."""


@dataclass(frozen=True)
class Item:
    id: str
    type: Literal["box", "measure", "structure"]
    classes: tuple[str, ...]
    metrics: tuple[str, ...]
    label_granularity: str
    note: str = ""

    @property
    def kind(self) -> str:
        return KIND_OF_GRANULARITY[self.label_granularity]


@dataclass(frozen=True)
class Taxonomy:
    domain: str
    items: Mapping[str, Item]
    id_map: Mapping[int, str]

    @property
    def classes(self) -> frozenset[str]:
        return frozenset(c for it in self.items.values() for c in it.classes)

    def item_of(self, cls: str) -> Item:
        for it in self.items.values():
            if cls in it.classes:
                return it
        raise TaxonomyError(f"class {cls!r} is not in taxonomy for domain {self.domain!r}")

    def resolve_id(self, idx: int) -> str:
        """Map a dataset's integer class id to a class name."""
        try:
            return self.id_map[idx]
        except KeyError:
            raise TaxonomyError(
                f"class id {idx} has no entry in id_map (known: {sorted(self.id_map)})") from None

    def items_for_kind(self, kind: str) -> list[Item]:
        return [it for it in self.items.values() if it.kind == kind]

    def check_kind(self, kind: str) -> None:
        """An adapter must be able to emit *some* item of its declared kind.

        一个域可以同时有多种粒度：轮胎的 A 类有框，C 类只有图像级判定。要求
        「所有 item 粒度一致」会逼着配置去撒谎，所以这里只要求该 kind 至少能承载
        一个检查项；具体某个类能否从这个 adapter 出来，由 `check_class_kind` 逐类判。
        """
        if not self.items_for_kind(kind):
            have = {it.id: it.label_granularity for it in self.items.values()}
            raise TaxonomyError(
                f"no item can be loaded from kind={kind!r}; declared granularities: {have}")

    def check_class_kind(self, cls: str, kind: str) -> None:
        it = self.item_of(cls)
        if it.kind != kind:
            raise TaxonomyError(
                f"class {cls!r} belongs to item {it.id!r} with granularity "
                f"{it.label_granularity!r} (kind={it.kind!r}), but the adapter emits {kind!r}")


def _require(cond: object, msg: str) -> None:
    # cond 常常是 `x and y` 的短路结果，类型上不是纯 bool；这里只关心真假
    if not cond:
        raise TaxonomyError(msg)


def load(path: str | Path) -> Taxonomy:
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    _require(isinstance(raw, dict), f"{p}: top level must be a mapping")
    domain = raw.get("domain")
    _require(isinstance(domain, str) and domain, f"{p}: missing domain")

    raw_items = raw.get("items")
    _require(isinstance(raw_items, dict) and raw_items, f"{p}: missing items")

    allowed_keys = {"type", "classes", "metrics", "label_granularity", "note"}
    seen: dict[str, str] = {}
    items: dict[str, Item] = {}
    for item_id, spec in raw_items.items():
        _require(isinstance(spec, dict), f"{p}: item {item_id} must be a mapping")
        extra = set(spec) - allowed_keys
        _require(not extra, f"{p}: item {item_id} has unknown keys {sorted(extra)}")

        typ = spec.get("type")
        _require(typ in TYPES, f"{p}: item {item_id} type {typ!r} not in {TYPES}")
        gran = spec.get("label_granularity", DEFAULT_GRANULARITY[typ])
        _require(gran in GRANULARITIES, f"{p}: item {item_id} granularity {gran!r} invalid")

        classes = spec.get("classes")
        _require(isinstance(classes, list) and classes and all(isinstance(c, str) and c for c in classes),
                 f"{p}: item {item_id} needs a non-empty list of class names")
        for c in classes:
            _require(c not in seen, f"{p}: class {c!r} declared twice ({seen.get(c)} and {item_id})")
            seen[c] = item_id

        metrics = spec.get("metrics")
        _require(isinstance(metrics, list) and metrics, f"{p}: item {item_id} needs metrics")

        items[item_id] = Item(id=item_id, type=typ, classes=tuple(classes),
                              metrics=tuple(metrics), label_granularity=gran,
                              note=str(spec.get("note", "")))

    raw_map = raw.get("id_map", {})
    _require(isinstance(raw_map, dict), f"{p}: id_map must be a mapping")
    id_map = {int(k): str(v) for k, v in raw_map.items()}
    for idx, name in id_map.items():
        _require(name in seen, f"{p}: id_map[{idx}] -> {name!r} is not a declared class")

    return Taxonomy(domain=domain, items=items, id_map=id_map)
