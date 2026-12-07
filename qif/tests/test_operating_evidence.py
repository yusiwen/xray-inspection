"""Operating point and evidence bundle: the two places a run can silently lie.

Both bugs guarded here were observed in this project, not imagined:

* a threshold carried across objects (AUC 0.87, zero detections)
* a summary that reported zero variance across three seeds because it read the
  same stale file three times

The evidence tests therefore concentrate on refusal: wrong domain, wrong data
hash, hand-edited verdict, artifact that no longer matches its hash.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from qif import evidence, operating
from qif.evaluate.base import EvalResult


# --------------------------------------------------------------------- operating

def test_candidates_include_fixed_and_quantiles() -> None:
    neg = np.linspace(0, 1, 100)
    pos = np.linspace(0.5, 1.5, 100)
    c = operating.candidates(neg, pos, domain="weld/test", data_sha="d" * 64)
    rules = {x.rule for x in c}
    assert any(r.startswith("quantile_of_negatives@") for r in rules)
    assert "fixed_0.5" in rules
    picked = operating.select(c)
    assert picked.budget == 0.05
    assert 0.0 <= picked.threshold <= 1.0


def test_require_rejects_other_domain(tmp_path: Path) -> None:
    op = operating.OperatingPoint(domain="tire/test", data_sha="a" * 64, threshold=0.5,
                                  budget=0.05, chosen_on="valid", rule="fixed_0.5")
    p = operating.save(op, tmp_path / "op.json")
    with pytest.raises(operating.UncalibratedDomain) as e:
        operating.require(p, domain="weld/test", data_sha="a" * 64)
    assert "recalibrate" in str(e.value)


def test_require_rejects_changed_data(tmp_path: Path) -> None:
    op = operating.OperatingPoint(domain="tire/test", data_sha="a" * 64, threshold=0.5,
                                  budget=0.05, chosen_on="valid", rule="fixed_0.5")
    p = operating.save(op, tmp_path / "op.json")
    with pytest.raises(operating.UncalibratedDomain) as e:
        operating.require(p, domain="tire/test", data_sha="b" * 64)
    assert "dataset changed" in str(e.value)


def test_require_explains_how_to_calibrate(tmp_path: Path) -> None:
    with pytest.raises(operating.UncalibratedDomain) as e:
        operating.require(tmp_path / "missing.json", "tire/test", "a" * 64)
    assert "--calibrate" in str(e.value)


def test_roundtrip(tmp_path: Path) -> None:
    op = operating.select(operating.candidates(
        np.linspace(0, 1, 50), np.linspace(0.4, 1.2, 50), domain="weld/test", data_sha="c" * 64))
    p = operating.save(op, tmp_path / "op.json")
    assert operating.load(p) == op


# ---------------------------------------------------------------------- evidence

def _result(sha: str = "a" * 64) -> EvalResult:
    return EvalResult(task="detection", domain="tire/test", data_sha=sha,
                      n={"images": 381}, metrics={"map50": 0.3, "top1": 0.31},
                      at_operating_point={"threshold": 0.49})


def _run(tmp_path: Path, verdict_measured: dict | None = None) -> Path:
    art = tmp_path / "best.pt"
    art.write_bytes(b"weights")
    r = evidence.Run(config_path=tmp_path / "cfg.yaml", root=tmp_path, seeds=[0])
    (tmp_path / "cfg.yaml").write_text("domain: tire\n", encoding="utf-8")
    r.doc["config"]["sha256"] = ""
    r.add_data("tire", {"sha": "a" * 64, "n_files": 1901, "n_bytes": 1, "splits": {},
                        "skipped": {}, "adapter": "tire_yolo"})
    r.add_result(_result())
    r.add_artifact("checkpoint", art)
    r.set_acceptance({"one_box_per_image_recall": 0.50},
                     verdict_measured or {"one_box_per_image_recall": 0.3123})
    return r.write(tmp_path / "run")


def test_verify_accepts_consistent_bundle(tmp_path: Path) -> None:
    doc = evidence.verify(_run(tmp_path))
    assert doc["acceptance"]["verdict"] == "fail"
    assert doc["acceptance"]["gap"] == pytest.approx(-0.1877)


def test_verify_rejects_edited_verdict(tmp_path: Path) -> None:
    p = _run(tmp_path)
    doc = json.loads(p.read_text())
    doc["acceptance"]["verdict"] = "pass"      # 手工把 fail 改成 pass
    p.write_text(json.dumps(doc))
    with pytest.raises(evidence.EvidenceError) as e:
        evidence.verify(p)
    assert "verdict edited by hand" in str(e.value)


def test_verify_rejects_unknown_data_sha(tmp_path: Path) -> None:
    p = _run(tmp_path)
    doc = json.loads(p.read_text())
    doc["results"][0]["data_sha"] = "f" * 64
    p.write_text(json.dumps(doc))
    with pytest.raises(evidence.EvidenceError) as e:
        evidence.verify(p)
    assert "not any manifest" in str(e.value)


def test_verify_rejects_missing_artifact(tmp_path: Path) -> None:
    p = _run(tmp_path)
    (tmp_path / "best.pt").unlink()
    with pytest.raises(evidence.EvidenceError) as e:
        evidence.verify(p)
    assert "missing" in str(e.value)


def test_verify_rejects_swapped_artifact(tmp_path: Path) -> None:
    p = _run(tmp_path)
    (tmp_path / "best.pt").write_bytes(b"other weights")
    with pytest.raises(evidence.EvidenceError) as e:
        evidence.verify(p)
    assert "hash mismatch" in str(e.value)


def test_verdict_requires_criteria() -> None:
    with pytest.raises(evidence.EvidenceError):
        evidence.verdict_of({}, {"x": 1.0})


def test_verdict_missing_measurement() -> None:
    with pytest.raises(evidence.EvidenceError):
        evidence.verdict_of({"x": 0.5}, {})
