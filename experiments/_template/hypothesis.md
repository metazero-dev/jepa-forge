# Experiment `<exp_id>`: `<short_title>`

- **Author / Date:** `<name>` / `<YYYY-MM-DD>`
- **Baseline Anchor:** `<baseline_id from results/baselines.json>`
- **Status:** `DRAFT` | `SCREENING` | `PROMOTED` | `PRUNED`

## 1. Target Bottleneck
Describe the specific empirical or theoretical failure mode observed in baseline `eval/` diagnostics (cite concrete metrics such as `blind_spot_gap`, `drift_ratio`, `shortcut_ratio`, or `TwoRoom` success rate).

## 2. Falsifiable Hypothesis
State the exact mechanistic prediction. What should improve, by how much, and why—under matched parameter count and training FLOPs?

## 3. Mechanism & Minimal Diff
List the exact files/modules changed and confirm `eval/` remains untouched.

## 4. Screening Gate (15–30 min Local RTX 5060 Ti)
- **Subset / Budget:** `<env, subset size, steps, seed>`
- **Pass Criterion:** `<e.g., shortcut_ratio reduced >= 25% and success_rate >= +X% with <= 10% overhead>`
- **Kill Criterion:** `<when to prune immediately>`

## 5. Promotion Gate (Multi-Seed + Ablations)
- **Full Budget:** `<3-5 seeds across target + regression envs>`
- **Required Ablations:** `<list one-factor-at-a-time ablations>`

## 6. Outcome & Verdict
Fill in after running `jepa_forge.ledger.record_run`:
- **Metrics Path:** `experiments/<exp_id>/metrics.json`
- **Observed Result:** `<numbers backed by metrics.json>`
- **Verdict:** `<PROMOTE / PRUNE + key lesson>`
