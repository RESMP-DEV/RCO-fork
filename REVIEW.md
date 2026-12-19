<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/RCO-fork

## What matters

- A change to the qparams sidecar keeps the `src/quant/` schema (`qweight`, `scales`, `zeros`, `perm`, `bits`, `group_size`, `sym`, `act_order`, `shape`, `dtype`, `schema`) readable by `run_build_checkpoint.py`.
- A change to `run_build_checkpoint.py prune --prune-mode zero` keeps tensor shapes and on-disk size unchanged, so the result loads in stock HF and vLLM.
- A change to `qwen4exp_weight_store_plan.py` keeps both verbs failing closed unless every planned candidate carries exact artifact byte-cost metadata.
- A change to a top-level script keeps `src/` added to `sys.path` on the first line of code.

## Blocking

- A change that writes a `<bw>_qparams.pt` sidecar without the keys the checkpoint packers consume.
- A change that lets `plan --emit-jobs` succeed on a candidate with `"kind": "nominal"`, a missing byte count, a missing source, or an uncovered candidate.
- A change that drops `src/` from `sys.path` in a top-level `run_*.py` or `rco_*.py` script.

## Accepted

- Accepted: the planner does not prove that a candidate artifact exists on disk or that a declared byte cost matches a real file (`README.md`).
- Accepted: `--prune-mode remove` with heterogeneous per-layer counts needs the `loaders/` per-layer loader patch to serve (`README.md`).

## Severity calibration

- **critical:** A sidecar or packed checkpoint that loads with wrong weights, or a budget constraint that no longer holds exactly.
- **high:** The qparams schema, the zero-mode shape contract, or the planner's fail-closed rule is broken.
- **medium:** A missing test under `tests/` or receipt under `evidence/` for the changed entry point.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- The command the pull request names for the touched entry point passes from the repository root, with its exit code in the PR body.
- A test under `tests/`, a receipt under `evidence/`, or a status row that the change must add or update.

<!-- Tool settings live in .openrabbit.yaml under reviews.tools, never in this file. -->
