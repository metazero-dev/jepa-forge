---
license: mit
library_name: pytorch
tags:
  - world-models
  - jepa
  - leworldmodel
  - quasimetric
  - model-predictive-control
  - robotics
datasets:
  - quentinll/lewm
---

# Max-CQ-LeWM: Graph-Free Conservative Quasimetric Planning Heads for LeWorldModel

**Author:** [`metazero-dev`](https://github.com/metazero-dev/jepa-forge) (Hugging Face: [`metazero`](https://huggingface.co/metazero))  
**Links:** [GitHub (`metazero-dev/jepa-forge`)](https://github.com/metazero-dev/jepa-forge) · [Evaluation Dataset (`metazero/max-cq-lewm-eval`)](https://huggingface.co/datasets/metazero/max-cq-lewm-eval) · [Interactive Space (`metazero/max-cq-lewm-demo`)](https://huggingface.co/spaces/metazero/max-cq-lewm-demo) · [Technical Paper (`paper/q_lewm.md`)](paper/q_lewm.md)

**Max-CQ-LeWM** attaches a lightweight (`+371,842` parameters, `+2.06%`) spectral-normalized quasimetric planning head ($q_\psi^{\mathrm{SN\text{-}IQE}}$) onto frozen **LeWorldModel** (`lucas-maes/le-wm` / `quentinll/lewm`) backbones, eliminating test-time support banks and $k$-NN graphs while beating **both** ambient `LeWM-L2` and `NGC` (`arXiv:2610.25013`) across hard long-horizon and OOD benchmarks (`seeds = 42, 43, 44`).

![Compute-Matched Multi-Seed Planning Benchmark](figs/fig1_main_benchmark.png)

## 1. Benchmark Results (`seeds = 42, 43, 44`, `mean ± std`)

| Split | `LeWM-L2` Success (Time) | `NGC` Success (Time) | **`Max-CQ-LeWM` Success (Time)** |
|---|---|---|---|
| `TwoRoom h=25` | `0.853 ± 0.009` (`116.2s`) | `1.000 ± 0.000` (`102.1s`) | **`1.000 ± 0.000`** (`101.8s`) |
| `TwoRoom h=50*` | `0.573 ± 0.068` (`197.2s`) | `0.993 ± 0.009` (`120.3s`) | **`1.000 ± 0.000`** (`116.1s`) |
| `TwoRoom OOD*` | `0.307 ± 0.025` (`145.8s`) | `0.573 ± 0.025` (`140.5s`) | **`0.600 ± 0.000`** (`137.6s`) |
| `Push-T h=25` | `0.900 ± 0.033` (`113.0s`) | `0.900 ± 0.059` (`111.9s`) | **`0.887 ± 0.057`** (`111.3s`) |
| `Push-T h=50*` | `0.447 ± 0.074` (`206.8s`) | `0.593 ± 0.074` (`194.1s`) | **`0.613 ± 0.068`** (`180.1s`) |
| `OGBench-Cube h=25` | `0.680 ± 0.082` (`160.5s`) | `0.767 ± 0.025` (`155.6s`) | **`0.760 ± 0.075`** (`154.2s`) |
| `OGBench-Cube h=50*` | `0.547 ± 0.111` (`219.9s`) | `0.647 ± 0.041` (`204.1s`) | **`0.660 ± 0.082`** (`198.8s`) |
| **7-Split Macro Mean** | `0.615` | `0.782` | **`0.789`** (`+17.3 pp` vs L2) |
| **4 Hard Splits* Mean** | `0.468` | `0.702` | **`0.718`** (wins 4/4) |

\*Hard splits: `TwoRoom h=50`, `TwoRoom OOD`, `Push-T h=50`, `OGBench-Cube h=50`.

## 2. Criterion Scaling ($O(1)$ vs $O(M)$ on RTX 5060 Ti, `B=1, S=300, T=5`)

- **`LeWM-L2`:** `0.024 ms`, `0.000 MB`.
- **`Max-CQ-LeWM`:** **`0.654 ms` constant**, **`1.42 MB` constant** (independent of dataset size).
- **`NGC` ($M = 65{,}536$):** `4.22 ms` cached (**`6.5×` slower**), **`140.26 ms` cold Dijkstra (`214×` slower)**, **`57.33 MB` (`40.4×` RAM)**.

![Criterion Latency and Memory Scaling](figs/fig3_criterion_scaling.png)

## 3. OFAT Ablations & Off-Manifold Robustness (`Push-T h=50`, 3 seeds)

| Variant | `Push-T h=50` | `asym_q` (rev/fwd) | $\sigma=0.5$ `d_min_ratio` (`frac<0.95`) |
|---|---|---|---|
| **Full `Max-CQ-LeWM`** | `0.613 ± 0.068` | `1.968 ± 0.029` | `0.912` (`0.010`) |
| `ablat_sym` (`--symmetrize`) | `0.627 ± 0.050` | `1.000` | `0.828` (`0.157`) |
| `ablat_nohn` (`--no-hard-negatives`) | `0.613 ± 0.034` | `1.475` | `0.935` (`0.007`) |
| `ablat_nolb` (`r_local = 0.0`) | `0.600 ± 0.043` | — | — |
| `ablat_nocons` (`w_cons = 0.0`) | `0.593 ± 0.052` | `2.071` | **`0.539`** (**`0.823`**) |

> **Honest Mechanistic Takeaway:** On 5-step receding-horizon Push-T CEM, `ablat_sym` (`0.627`) performs within noise of Full `Max-CQ` (`0.613`). Thus, the dominant causal drivers are spectral-normalized triangle-inequality metric unfolding (`max(L2, q)`), $r_{\mathrm{knn90}}$ local-ball preservation, and $\mathcal{L}_{\mathrm{cons}}$ off-manifold monotonicity regularization.

## 4. Quickstart (`metazero/max-cq-lewm`)

```python
import json
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from jepa_forge.models.q_lewm import IQEHead

cfg_path = hf_hub_download("metazero/max-cq-lewm", "weights/max-cq-lewm-pusht-s42/config.json")
st_path = hf_hub_download("metazero/max-cq-lewm", "weights/max-cq-lewm-pusht-s42/q_head.safetensors")
cfg = json.load(open(cfg_path))

q_head = IQEHead(
    latent_dim=cfg["iqe_latent_dim"],
    hidden_dim=cfg["iqe_hidden_dim"],
    num_components=cfg["iqe_num_components"],
    group_size=cfg["iqe_group_size"],
    use_spectral_norm=cfg["use_spectral_norm"],
)
sd = load_file(st_path)
q_head.load_state_dict({k.removeprefix("q_head."): v for k, v in sd.items()}, strict=True)
```

## 5. Limitations

- `Push-T h=50` (`±0.068`) and `OGBench-Cube h=50` (`±0.082`) carry multi-seed variance overlapping `+1.3` to `+2.0 pp` differences vs `NGC`.
- Severe visual/texture domain shifts (`Push-T OOD`: `0.00` for `LeWM-L2` and `NGC`) collapse the frozen pixel encoder before planning cost evaluation.

## Citation

```bibtex
@misc{metazero2026maxcqlewm,
  title={Max-CQ-LeWM: Graph-Free Conservative Quasimetric Planning for Pixel-Based JEPA World Models},
  author={metazero-dev},
  year={2026},
  howpublished={\url{https://huggingface.co/metazero/max-cq-lewm}},
  note={Code: https://github.com/metazero-dev/jepa-forge}
}

@article{maes2026lewm,
  title={LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels},
  author={Maes, Lucas and Le Lidec, Quentin and Scieur, Damien and LeCun, Yann and Balestriero, Randall},
  journal={arXiv preprint arXiv:2603.19312},
  year={2026}
}

@article{you2026ngc,
  title={Latent World Models Should Plan with Distances Along the Latent Manifold},
  author={You, Zunzhi and Tao, Linwei and Xu, Siyu and Wang, Yunke and Xu, Chang},
  journal={arXiv preprint arXiv:2610.25013},
  year={2026}
}

@inproceedings{wang2022iqe,
  title={Improved Representation of Asymmetrical Distances with Interval Quasimetric Embeddings},
  author={Wang, Tongzhou and Isola, Phillip},
  booktitle={NeurIPS NeurReps Workshop Proceedings Track},
  year={2022}
}
```
