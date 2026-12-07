# Frozen Evaluation Contract (`eval/`)

Once canonical baselines are recorded in `results/baselines.json`, the evaluation harness in `eval/` is **frozen**.

## Rules

1. **No In-Branch Edits:** Experiment branches testing new models, regularizers, or planners MUST NOT modify evaluation metrics, dataset splits, planner budgets, or environment seeds in `eval/`.
2. **Schema Compliance:** Every recorded baseline and promoted experiment must emit metrics conforming to `eval/schema.json`.
3. **Modifying `eval/`:** Any change to an evaluation metric, split, or protocol requires:
   - An explicit major `schema_version` bump in `eval/schema.json`;
   - Re-running and re-recording all baselines in `results/baselines.json` under the new schema version.
