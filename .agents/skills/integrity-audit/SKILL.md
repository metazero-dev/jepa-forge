---
name: integrity-audit
description: >-
  Run a ScientistTwo-style adversarial integrity audit on code, evaluation
  logs, claims, and citations before accepting results or publishing. Use after
  `ablation-evolve` and before `hf-github-release` or writing final reports.
---

# Adversarial Integrity Audit

Prevent reward hacking, eval leakage, method-vs-code drift, and citation hallucinations before claiming any result.

## Procedure

1. **Freeze & Diff Check:**
   - Run `git diff main -- eval/` (or against the baseline lock commit) and verify `eval/` has zero unauthorized modifications.
   - Confirm all promoted `metrics.json` files show `"dirty": false` and a valid `commit_sha`.
2. **Fresh-Context Adversarial Subagent Review:**
   - Invoke a fresh read-only `research` subagent (no sunk-cost bias from implementation) with the experiment diff, `hypothesis.md`, `metrics.json`, and any draft text in `paper/` or `README.md`.
   - Ask it explicitly to hunt for:
     - Data/eval leakage or cherry-picked seeds/hyperparameters;
     - Unmatched compute/parameter budgets vs. baselines;
     - Method-vs-code discrepancies (claims in prose that do not match actual tensor math);
     - Missing negative controls or unstated failure modes.
3. **Clean Re-Execution Check:**
   - Re-run the headline evaluation command from a clean working tree and verify reproduced metrics match `metrics.json`.
4. **Citation & Literature Audit:**
   - If `paper/` contains drafts or `references.bib`, run the `citation-checker` skill to verify every arXiv ID, author list, and attributed claim against primary sources.

## Validation Gate

- Zero unresolved `HIGH` or `CRITICAL` findings from the adversarial reviewer.
- Clean re-execution reproduces reported headline metrics.
- All citations verified by `citation-checker`.
