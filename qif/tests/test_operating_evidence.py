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


def _op_doc(domain: str = "tire/valid", sha: str = "a" * 64, n: int = 2) -> dict:
    """A minimal calibration record: two rules, one baseline, one chosen."""
    cands = [operating.OperatingPoint(domain=domain, data_sha=sha, threshold=0.49291,
                                      budget=0.5, chosen_on="valid",
                                      rule="max_recall_within_budget@0.5FPPI",
                                      metrics_at_op={"recall": 0.0709, "fppi": 0.48}),
             operating.OperatingPoint(domain=domain, data_sha=sha, threshold=0.5,
                                      budget=0.5, chosen_on="fixed", rule="fixed_0.5",
                                      metrics_at_op={"recall": 0.0612, "fppi": 0.51})]
    return operating.doc(domain=domain, data_sha=sha, chosen=cands[0], cands=cands[:n])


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
    r.set_operating(_op_doc())
    r.set_acceptance({"one_box_per_image_recall": {"bar": 0.50, "source": "产品决策"}},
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

# ------------------------------------------------- P2: 候选集与多 seed 的规则

def test_compare_puts_every_candidate_beside_the_baseline() -> None:
    cands = operating.candidates(np.linspace(0, 1, 100), np.linspace(0.5, 1.5, 100),
                                 domain="weld/test", data_sha="d" * 64)
    rows = operating.compare(cands, "fixed_0.5")
    assert len(rows) == len(cands)
    assert sum(r["is_baseline"] for r in rows) == 1
    assert all("delta_vs_baseline" in r for r in rows)


def test_compare_refuses_a_missing_baseline() -> None:
    cands = operating.candidates(np.linspace(0, 1, 20), np.linspace(0.5, 1.0, 20),
                                 domain="weld/test", data_sha="d" * 64)
    with pytest.raises(KeyError):
        operating.compare(cands, "no_such_rule")


def test_doc_refuses_a_single_rule() -> None:
    one = [operating.OperatingPoint(domain="tire/valid", data_sha="a" * 64, threshold=0.5,
                                    budget=0.5, chosen_on="fixed", rule="fixed_0.5")]
    with pytest.raises(operating.UncalibratedDomain) as e:
        operating.doc(domain="tire/valid", data_sha="a" * 64, chosen=one[0], cands=one)
    assert "at least two" in str(e.value)


def test_require_doc_needs_the_candidates_file(tmp_path: Path) -> None:
    with pytest.raises(operating.UncalibratedDomain) as e:
        operating.require_doc(tmp_path / "tire.candidates.json", "tire/valid", "a" * 64)
    assert "--calibrate" in str(e.value)


def test_require_doc_rejects_a_one_rule_file(tmp_path: Path) -> None:
    d = _op_doc()
    d["candidates"] = d["candidates"][:1]
    p = tmp_path / "op.candidates.json"
    operating.save_doc(d, p)
    with pytest.raises(operating.UncalibratedDomain) as e:
        operating.require_doc(p, "tire/valid", "a" * 64)
    assert "preference" in str(e.value)


def test_verify_rejects_bundle_without_operating_block(tmp_path: Path) -> None:
    p = _run(tmp_path)
    doc = json.loads(p.read_text())
    doc["operating"] = {}
    p.write_text(json.dumps(doc))
    with pytest.raises(evidence.EvidenceError) as e:
        evidence.verify(p)
    assert "operating block" in str(e.value)


def test_verify_rejects_edited_winner(tmp_path: Path) -> None:
    p = _run(tmp_path)
    doc = json.loads(p.read_text())
    doc["operating"]["chosen"]["threshold"] = 0.99      # 换成没量过的阈值
    p.write_text(json.dumps(doc))
    with pytest.raises(evidence.EvidenceError) as e:
        evidence.verify(p)
    assert "winner was edited in" in str(e.value)


def test_verify_rejects_multi_seed_without_spread(tmp_path: Path) -> None:
    art = tmp_path / "best.pt"
    art.write_bytes(b"w")
    r = evidence.Run(config_path=tmp_path / "cfg.yaml", root=tmp_path, seeds=[0, 1, 2])
    (tmp_path / "cfg.yaml").write_text("domain: tire\n", encoding="utf-8")
    r.doc["config"]["sha256"] = ""
    r.add_data("tire", {"sha": "a" * 64, "n_files": 1, "n_bytes": 1, "splits": {},
                        "skipped": {}, "adapter": "tire_yolo"})
    r.add_result(_result())
    r.add_artifact("checkpoint", art)
    r.set_operating(_op_doc())
    r.set_acceptance({"one_box_per_image_recall": {"bar": 0.5, "source": "x"}},
                     {"one_box_per_image_recall": 0.31})
    p = r.write(tmp_path / "run")
    with pytest.raises(evidence.EvidenceError) as e:
        evidence.verify(p)
    assert "spread" in str(e.value)


def test_aggregate_reports_mean_and_sd() -> None:
    from qif import acceptance as acc
    a = acc.aggregate([{"dice": 0.6504}, {"dice": 0.5852}, {"dice": 0.5207}])
    assert a["dice"]["mean"] == pytest.approx(0.5854, abs=1e-4)
    assert a["dice"]["sd"] == pytest.approx(0.0649, abs=1e-3)
    assert a["dice"]["n"] == 3


def test_bar_without_source_is_refused() -> None:
    from qif import acceptance as acc
    with pytest.raises(acc.AcceptanceError) as e:
        acc.require_sources({"dice": 0.5})
    assert "without a source" in str(e.value)
    ok = acc.require_sources({"dice": {"bar": 0.5, "source": "产品决策"}})
    assert ok["dice"].source == "产品决策"
