# Staged `Max-CQ-LeWM` Head Weights (`.safetensors`)

**Author:** [`metazero-dev`](https://github.com/metazero-dev/jepa-forge) (Hugging Face: [`metazero`](https://huggingface.co/metazero))  
**Hub Model:** [`metazero/max-cq-lewm`](https://huggingface.co/metazero/max-cq-lewm)

Each directory contains a lightweight (`+371,842` parameters, `~1.43 MB` file) `q_head.safetensors` planning head and `config.json` trained from frozen offline `LeWM` pixel latents (zero state, proprioception, or reward access).

> **Note:** `*.safetensors` binaries are ignored by git (`.gitignore`) and staged locally here for Hugging Face Hub / GitHub Release asset upload.

| Checkpoint | Env | Seed | $r_{\mathrm{knn90}}$ | Trainable Params | StateDict Scalars | File Size | Reload Max Diff |
|---|---|---|---|---|---|---|---|
| `max-cq-lewm-tworoom-s42` | `TwoRoom` | `42` | `7.5429` | `371,842` | `374,274` | `1.43 MB` | `0.0` |
| `max-cq-lewm-tworoom-s43` | `TwoRoom` | `43` | `7.4817` | `371,842` | `374,274` | `1.43 MB` | `0.0` |
| `max-cq-lewm-tworoom-s44` | `TwoRoom` | `44` | `7.4981` | `371,842` | `374,274` | `1.43 MB` | `0.0` |
| `max-cq-lewm-pusht-s42` | `Push-T` | `42` | `11.5207` | `371,842` | `374,274` | `1.43 MB` | `0.0` |
| `max-cq-lewm-pusht-s43` | `Push-T` | `43` | `11.4897` | `371,842` | `374,274` | `1.43 MB` | `0.0` |
| `max-cq-lewm-pusht-s44` | `Push-T` | `44` | `11.5788` | `371,842` | `374,274` | `1.43 MB` | `0.0` |
| `max-cq-lewm-cube-s42` | `OGBench-Cube` | `42` | `10.3961` | `371,842` | `374,274` | `1.43 MB` | `0.0` |
| `max-cq-lewm-cube-s43` | `OGBench-Cube` | `43` | `10.3738` | `371,842` | `374,274` | `1.43 MB` | `0.0` |
| `max-cq-lewm-cube-s44` | `OGBench-Cube` | `44` | `10.3252` | `371,842` | `374,274` | `1.43 MB` | `0.0` |
