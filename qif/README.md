# qif — quality inspection framework

The book (`labs/`) teaches the method on one workpiece, spelled out. This package
is the same method with the workpiece pushed into an adapter: a second product
line should cost a YAML file and about sixty lines of Python, not a new pipeline.

Nothing in `qif/` imports `labs/`. The two trees meet in exactly one place,
`qif/tests/test_regression_numbers.py`, which asserts that both produce the same
numbers for the same checkpoints. That test is the reason to trust the
abstraction: if it ever goes green while the numbers moved, the abstraction is
hiding something.

## What is fixed, and why

| Contract | File | Why it is fixed |
|---|---|---|
| Sample: three label regimes | `schema.py` | This project has boxes (tyres), image-level verdicts (welds) and masks (KSDD2). Frameworks that pick one make two thirds of the data lie. |
| Coordinates normalised | `schema.py` | One conversion at the adapter boundary. Everything downstream stops asking "pixels in which space?". |
| Classes are strings | `schema.py`, `taxonomy.py` | `CLASS_NAMES = {0: ...}` inside a training script is why the lab code cannot be reused on another dataset. |
| One result shape | `evaluate/base.py` | Scalars in `metrics`, distributions in `extras`. |
| Operating point bound to (domain, data hash) | `operating.py` | Measured failure: AUC 0.870 with zero detections when a threshold travelled between objects. |
| A calibration records its losers | `operating.py`, `evidence.py` | Measured failure: the rule that maximises validation Dice inside a budget **lost 0.049 Dice to a flat 0.50** across three seeds. One rule kept is a preference; two measured is a decision someone can audit. |
| A bar carries its source | `acceptance.py` | A bar read off the run's own result is not a bar. `require_sources()` refuses acceptance criteria that do not say who decided them. |
| Evidence bundle | `evidence.py` | The verdict is recomputed from criteria and measured, so a hand-edited `pass` is an error. |

## Run it

```bash
# 1. calibrate: pick a threshold on the validation split, record every alternative
python -m qif.runner --config configs/weld.yaml --calibrate

# 2. evaluate: refuses to start if the operating point is for another domain or
#    another dataset, or if the calibration kept fewer than two candidate rules
python -m qif.runner --config configs/weld.yaml --eval-only

# 2b. multi-seed: mean ± sd, and the bar is applied to the mean
python -m qif.runner --config configs/tire.yaml --eval-only --seeds 0,1,2

# 3. check the bundle
python -c "from qif.evidence import verify; verify('qif_runs/runs/<id>/run.json')"
```

`--eval-only` failing with `UncalibratedDomain` is the normal first run, not a
bug. The message tells you the calibration command.

## Add a dataset in five steps

1. **`taxonomy/<domain>.yaml`** — items with `type` (`box` / `measure` /
   `structure`), class names, metrics, and `label_granularity`
   (`instance` / `image` / `pixel`). Types and granularities are separate on
   purpose: a weld discontinuity is "find something" but is only labelled per
   image.
2. **`qif/adapters/<domain>.py`** — subclass `Adapter`, implement `_scan`,
   `_build`, `path_of`; about sixty lines. Convert pixels to normalised `xyxy`
   here and nowhere else. Record anything you skip in `self.skipped`.
3. **`configs/<domain>.yaml`** — adapter, root, taxonomy, task, acceptance bar.
4. **`--calibrate`** — writes `qif_runs/<domain>.json` (the chosen point) and
   `qif_runs/<domain>.candidates.json` (every rule measured, with its distance
   from the baseline).
5. **`--eval-only`** — writes `qif_runs/runs/<run_id>/run.json`, verified on write.

Skipping step 4 means the evaluation will not start. That is the design.

## Tasks supported

| task | metric set | calibration |
|---|---|---|
| `detection` | mAP@0.5, recall@fixed FPPI, one-box-per-image | `max_recall_within_budget@<n>FPPI` from a sweep, across three FPPI budgets, plus the sweep point nearest 0.5 |
| `image_level` | AUC, recall at fixed false-alarm budgets | quantile of negatives at 1/5/10%, plus `fixed_0.5` |
| `segmentation` | Dice, IoU, image recall, overkill, width error | `max_dice_within_budget`, the budget-lowest variant, and `fixed_0.5` |

Every task keeps a naive `fixed_0.5` candidate, because in this project the naive
rule has already won once: on validation-selected segmentation thresholds the
argmax rule lost 0.049 Dice to a flat 0.50. The comparison table is stored in the
evidence bundle, and `verify()` refuses a bundle whose chosen threshold is not
among the recorded candidates.

`configs/ksdd2.yaml` sets `chosen_on: test` because KSDD2 ships no validation
split. That makes its number self-calibrated and therefore optimistic: it gives
Dice 0.652 where the book's validation-calibrated run gives 0.585 ± 0.065. The
field exists so the choice is visible, not so it can be forgotten.

## What P2 added

- **Rule library**: three rule families per task, the naive `fixed_0.5` among
  them, and the whole set is a required part of the bundle. A single-rule
  calibration is refused at both ends (`--calibrate` will not write it,
  `verify()` will not accept it).
- **Multi-seed**: `seeds:` in the config or `--seeds 0,1,2`; per-seed results,
  `aggregate` with mean/sd/min/max, and the bar applied to the mean. A bundle
  claiming several seeds without a spread block fails verification.
- **`acceptance.py`**: bars carry a `source`, verdicts and gaps are computed in
  one place, and `require_sources()` turns "where did 0.5 come from?" into a
  startup error instead of a review question.

## What it still does not do

- No training loop: `--eval-only` and `--calibrate` only. Training still lives in
  the labs, which is deliberate — the labs are the teaching artifact.
- No model registry, no service, no UI. See `PLAN-QIF.md` §1.2 for the list of
  things deliberately not built.

## Tests

```bash
env -u PYTHONPATH .venv/bin/python -m pytest qif/tests -q     # ~4 min, needs GPU + data
bash scripts/verify.sh --with-qif                              # 书 + 框架一起验
```

- `test_schema.py` — three regimes, mixed-kind refusals, degenerate boxes.
- `test_taxonomy.py` — three real files plus seven malformed ones that must fail.
- `test_adapters_contract.py` — six assertions applied to all three adapters
  (real data; skips loudly when absent), plus per-dataset count assertions.
- `test_detection_parity.py` — imports `labs/10/eval.py` and compares outputs.
- `test_operating_evidence.py` — refusals: wrong domain, changed data, edited
  verdict, swapped artifact, missing operating block, edited winner, single-rule
  calibration, multi-seed bundle without a spread; plus the comparison table and
  mean±sd aggregation.
- `test_segmentation_parity.py` — same parity idea against `labs/11`.
- `test_regression_numbers.py` — the gate: reproduce the published numbers, six of
  them (three detection seeds, three segmentation seeds) plus two cross-domain AUCs.
