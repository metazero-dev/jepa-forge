"""Frozen multi-benchmark & stress-split evaluation runner matching lucas-maes/le-wm."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import json
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import hydra
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms

from jepa_forge.diagnostics import (
    isotropy_metrics,
    planning_shortcut_metrics,
    rollout_drift_metrics,
    sliced_gaussianity,
)
from jepa_forge.ledger import record_run, validate_eval_metrics


def _build_img_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=img_size),
        ]
    )


def _load_model(ckpt_dir: Path, device: str) -> torch.nn.Module:
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")
    if ckpt_dir.parent.name == "checkpoints" and (ckpt_dir / "config.json").exists():
        model = swm.wm.utils.load_pretrained(
            ckpt_dir.name, cache_dir=str(ckpt_dir.parent.parent)
        )
    else:
        pt_files = list(ckpt_dir.glob("*.pt"))
        if len(pt_files) != 1:
            raise ValueError(f"Expected 1 .pt file in {ckpt_dir}, found {len(pt_files)}.")
        config_path = ckpt_dir / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Missing config.json in {ckpt_dir}.")
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        model = hydra.utils.instantiate(cfg)
        state_dict = torch.load(pt_files[0], map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict, strict=True)

    model = model.to(device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    return model


def _resolve_h5_path(data_dir: Path, dataset_name: str) -> Path:
    candidates = [
        data_dir / f"{dataset_name}.h5",
        data_dir / "datasets" / f"{dataset_name}.h5",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Dataset '{dataset_name}.h5' not found in {candidates}.")


def _encode_frames(
    model: torch.nn.Module,
    frames_hwc: np.ndarray,
    img_tf: transforms.Compose,
    device: str,
    batch_size: int = 128,
) -> np.ndarray:
    """Transform HWC uint8/float images (N, H, W, C) and encode into (N, D) embeddings."""
    dtype = next(model.parameters()).dtype
    latents: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(frames_hwc), batch_size):
            batch_np = frames_hwc[start : start + batch_size]
            chw_tensors = [
                img_tf(torch.from_numpy(np.ascontiguousarray(np.transpose(frame, (2, 0, 1)))))
                for frame in batch_np
            ]
            batch = torch.stack(chw_tensors, dim=0).to(device=device, dtype=dtype)
            out = model.encode({"pixels": batch.unsqueeze(1)})["emb"][:, 0]
            latents.append(out.detach().cpu().float().numpy())
    return np.concatenate(latents, axis=0)


class _EnsureGoalWrapper(gym.Wrapper):
    """Ensure episodic envs (e.g. TwoRoomEnv) expose rendered `goal` in info dict."""

    def _inject_goal(self, info: dict[str, Any]) -> dict[str, Any]:
        if "goal" not in info and getattr(self.env.unwrapped, "_target_img", None) is not None:
            t = self.env.unwrapped._target_img
            if torch.is_tensor(t):
                arr = t.permute(1, 2, 0).detach().cpu().numpy() if t.shape[0] in (1, 3) else t.detach().cpu().numpy()
            else:
                arr = np.asarray(t)
            info["goal"] = arr
        return info

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        return obs, self._inject_goal(info)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated, self._inject_goal(info)


class _ObservingSolver:
    """Thin Solver wrapper capturing CEM-planned latent rollouts without altering RNG."""

    def __init__(self, solver: Any, model: torch.nn.Module) -> None:
        self._solver = solver
        self._model = model
        self._device = solver.device
        self._dtype = solver.dtype
        self.planned_trajectories: list[np.ndarray] = []

    def configure(self, *, action_space: Any, n_envs: int, config: Any) -> None:
        self._solver.configure(action_space=action_space, n_envs=n_envs, config=config)

    @property
    def n_envs(self) -> int:
        return self._solver.n_envs

    @property
    def action_dim(self) -> int:
        return self._solver.action_dim

    @property
    def horizon(self) -> int:
        return self._solver.horizon

    @property
    def dtype(self) -> torch.dtype:
        return self._solver.dtype

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self.solve(*args, **kwargs)

    @torch.inference_mode()
    def solve(
        self, info_dict: dict[str, Any], init_action: torch.Tensor | None = None
    ) -> dict[str, Any]:
        outputs = self._solver.solve(info_dict, init_action=init_action)
        pixels = info_dict["pixels"]
        rollout_info = {
            "pixels": pixels.to(device=self._device, dtype=self._dtype).unsqueeze(1)
        }
        act_seq = outputs["actions"].to(device=self._device, dtype=self._dtype).unsqueeze(1)
        rolled = self._model.rollout(rollout_info, act_seq)
        planned = rolled["predicted_emb"][:, 0].detach().cpu().float().numpy()
        for idx in range(planned.shape[0]):
            self.planned_trajectories.append(planned[idx])
        return outputs


def _compute_rollout_drift(
    model: torch.nn.Module,
    dataset: Any,
    action_scaler: preprocessing.StandardScaler,
    img_tf: transforms.Compose,
    horizon: int,
    action_block: int,
    num_seqs: int,
    seed: int,
    device: str,
) -> dict[str, Any]:
    history_size = int(getattr(model.predictor, "num_frames", 3))
    num_frames = history_size + horizon
    num_act_blocks = num_frames - 1
    needed_steps = num_act_blocks * action_block + 1

    action_col = dataset.get_col_data("action")
    candidates: list[tuple[int, int]] = []
    for ep_idx, length in enumerate(dataset.lengths):
        if int(length) < needed_steps:
            continue
        offset = int(dataset.offsets[ep_idx])
        ep_actions = action_col[offset : offset + int(length)]
        for start in range(0, int(length) - needed_steps + 1, action_block):
            act_window = ep_actions[start : start + num_act_blocks * action_block]
            if not np.isnan(act_window).any():
                candidates.append((ep_idx, start))

    if not candidates:
        raise RuntimeError("No valid NaN-free sequences found for rollout drift.")

    rng = np.random.default_rng(seed)
    n_take = min(num_seqs, len(candidates))
    chosen_idx = rng.choice(len(candidates), size=n_take, replace=False)

    dataset._open()
    h5_pixels = dataset.h5_file["pixels"]
    dtype = next(model.parameters()).dtype

    pixel_seqs: list[torch.Tensor] = []
    action_seqs: list[np.ndarray] = []
    for idx in chosen_idx:
        ep_idx, start = candidates[int(idx)]
        g_start = int(dataset.offsets[ep_idx]) + start
        frame_indices = [g_start + k * action_block for k in range(num_frames)]
        raw_frames = h5_pixels[frame_indices]
        if raw_frames.ndim == 4 and raw_frames.shape[1] in (1, 3) and raw_frames.shape[-1] not in (1, 3):
            chw_frames = raw_frames
        else:
            chw_frames = np.transpose(raw_frames, (0, 3, 1, 2))
        tf_frames = torch.stack(
            [img_tf(torch.from_numpy(np.ascontiguousarray(f))) for f in chw_frames], dim=0
        )
        pixel_seqs.append(tf_frames)

        raw_acts = action_col[g_start : g_start + num_act_blocks * action_block]
        scaled_acts = action_scaler.transform(raw_acts).reshape(num_act_blocks, -1)
        action_seqs.append(scaled_acts)

    pixels_tensor = torch.stack(pixel_seqs, dim=0).to(device=device, dtype=dtype)
    actions_tensor = torch.from_numpy(np.stack(action_seqs, axis=0)).to(
        device=device, dtype=dtype
    )

    with torch.inference_mode():
        all_emb = model.encode({"pixels": pixels_tensor})["emb"]
        true_latents = all_emb[:, history_size:].detach().cpu().float().numpy()

        rollout_out = model.rollout(
            {"pixels": pixels_tensor[:, :history_size].unsqueeze(1)},
            actions_tensor.unsqueeze(1),
            history_size=history_size,
        )
        pred_latents = (
            rollout_out["predicted_emb"][:, 0, history_size:]
            .detach()
            .cpu()
            .float()
            .numpy()
        )

    return rollout_drift_metrics(pred_latents, true_latents)


def run_from_config(
    cfg: dict[str, Any],
    *,
    config_path: Path | None = None,
    repo_root: Path | None = None,
) -> Path:
    """Execute frozen multi-benchmark evaluation + diagnostics and write metrics.json."""
    root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
    seed = int(cfg["seed"])
    eval_cfg = cfg["eval"]
    plan_cfg = cfg["plan_config"]
    solver_cfg = cfg["solver"]
    world_cfg = dict(cfg["world"])

    num_eval = int(eval_cfg["num_eval"])
    goal_offset_steps = int(eval_cfg.get("goal_offset_steps", 25))
    eval_budget = int(eval_cfg["eval_budget"])
    img_size = int(eval_cfg["img_size"])
    eval_mode = str(eval_cfg.get("mode", "dataset"))
    horizon = int(plan_cfg["horizon"])
    receding_horizon = int(plan_cfg["receding_horizon"])
    action_block = int(plan_cfg["action_block"])

    assert horizon * action_block <= eval_budget, (
        "Planning horizon * action_block must be <= eval_budget."
    )

    device = str(solver_cfg.get("device", "cuda"))
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested for evaluation, but CUDA is unavailable.")

    ckpt_dir = (root / cfg["checkpoint_dir"]).resolve()
    data_dir = (root / cfg["data_dir"]).resolve()
    output_dir = (root / cfg["output_dir"]).resolve()
    h5_path = _resolve_h5_path(data_dir, str(cfg["dataset_name"]))

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()

    model = _load_model(ckpt_dir, device=device)
    param_count = int(sum(p.numel() for p in model.parameters()))

    keys_to_cache = list(cfg.get("dataset", {}).get("keys_to_cache", ["action", "proprio"]))
    dataset = swm.data.HDF5Dataset(
        path=str(h5_path),
        keys_to_cache=keys_to_cache,
    )

    process: dict[str, Any] = {}
    for col in keys_to_cache:
        if col == "pixels":
            continue
        scaler = preprocessing.StandardScaler()
        col_data = dataset.get_col_data(col)
        if col_data.ndim == 1:
            col_data = col_data[:, None]
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        scaler.fit(col_data)
        process[col] = scaler
        if col != "action":
            process[f"goal_{col}"] = scaler

    img_tf = _build_img_transform(img_size)
    transform = {"pixels": img_tf, "goal": img_tf}

    base_solver = swm.solver.CEMSolver(
        model=model,
        batch_size=int(solver_cfg["batch_size"]),
        num_samples=int(solver_cfg["num_samples"]),
        var_scale=float(solver_cfg["var_scale"]),
        n_steps=int(solver_cfg["n_steps"]),
        topk=int(solver_cfg["topk"]),
        device=device,
        seed=seed,
    )
    observing_solver = _ObservingSolver(base_solver, model=model)
    plan_config = swm.PlanConfig(
        horizon=horizon,
        receding_horizon=receding_horizon,
        action_block=action_block,
    )
    policy = swm.policy.WorldModelPolicy(
        solver=observing_solver,
        config=plan_config,
        process=process,
        transform=transform,
    )

    env_name = str(world_cfg.pop("env_name"))
    num_envs = int(world_cfg.pop("num_envs", num_eval))
    max_episode_steps = int(
        world_cfg.pop(
            "max_episode_steps",
            eval_budget if eval_mode == "episodic" else 2 * eval_budget,
        )
    )
    pre_wrappers = [_EnsureGoalWrapper] if eval_mode == "episodic" else None
    world = swm.World(
        env_name=env_name,
        num_envs=num_envs,
        max_episode_steps=max_episode_steps,
        image_shape=(img_size, img_size),
        pre_wrappers=pre_wrappers,
        **world_cfg,
    )
    try:
        world.set_policy(policy)
        if eval_mode == "dataset":
            col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
            ep_idx_arr = dataset.get_col_data(col_name)
            step_idx_arr = dataset.get_col_data("step_idx")
            episode_len = np.asarray(dataset.lengths, dtype=np.int64)
            max_start_idx = episode_len - goal_offset_steps - 1
            max_start_per_row = max_start_idx[ep_idx_arr]
            valid_mask = step_idx_arr <= max_start_per_row
            valid_indices = np.nonzero(valid_mask)[0]

            rng = np.random.default_rng(seed)
            random_episode_indices = rng.choice(
                len(valid_indices) - 1, size=num_eval, replace=False
            )
            random_episode_indices = np.sort(valid_indices[random_episode_indices])
            row_data = dataset.get_row_data(random_episode_indices)
            eval_episodes = row_data[col_name]
            eval_start_idx = row_data["step_idx"]

            eval_results = world.evaluate(
                dataset=dataset,
                start_steps=eval_start_idx.tolist(),
                goal_offset=goal_offset_steps,
                eval_budget=eval_budget,
                episodes_idx=eval_episodes.tolist(),
                callables=eval_cfg.get("callables"),
            )
        elif eval_mode == "episodic":
            eval_results = world.evaluate(
                episodes=num_eval,
                seed=seed,
                options=eval_cfg.get("options"),
                reset_mode="wait" if num_envs == num_eval else "auto",
            )
        else:
            raise ValueError(f"Unsupported eval.mode: {eval_mode!r}")
    finally:
        world.close()

    success_rate = float(np.mean(eval_results["episode_successes"]))

    dataset._open()
    total_rows = int(dataset.h5_file["pixels"].shape[0])
    n_support = min(int(eval_cfg.get("num_support_frames", 2048)), total_rows)
    support_idx = np.sort(
        np.random.default_rng(seed).choice(total_rows, size=n_support, replace=False)
    )
    raw_support = dataset.h5_file["pixels"][support_idx]
    if raw_support.ndim == 4 and raw_support.shape[1] in (1, 3) and raw_support.shape[-1] not in (1, 3):
        raw_support = np.transpose(raw_support, (0, 2, 3, 1))
    support_latents = _encode_frames(model, raw_support, img_tf, device=device)

    latent_diagnostics = {
        **isotropy_metrics(support_latents),
        **sliced_gaussianity(
            support_latents,
            num_random_slices=int(eval_cfg.get("num_random_slices", 64)),
            top_k=int(eval_cfg.get("top_k_slices", 4)),
            seed=seed,
        ),
    }

    if not observing_solver.planned_trajectories:
        raise RuntimeError("No CEM planned trajectories were captured during evaluation.")

    knn_k = int(eval_cfg.get("knn_k", 5))
    shortcut_runs = [
        planning_shortcut_metrics(traj, support_latents, k=knn_k)
        for traj in observing_solver.planned_trajectories
    ]
    per_step_nn = np.mean(
        [r["per_step_nn_dist"] for r in shortcut_runs], axis=0
    ).tolist()
    planning_shortcut = {
        "max_nn_dist": float(np.mean([r["max_nn_dist"] for r in shortcut_runs])),
        "terminal_nn_dist": float(np.mean([r["terminal_nn_dist"] for r in shortcut_runs])),
        "shortcut_ratio": float(np.mean([r["shortcut_ratio"] for r in shortcut_runs])),
        "per_step_nn_dist": [float(v) for v in per_step_nn],
    }

    rollout_drift = _compute_rollout_drift(
        model=model,
        dataset=dataset,
        action_scaler=process["action"],
        img_tf=img_tf,
        horizon=horizon,
        action_block=action_block,
        num_seqs=int(eval_cfg.get("num_rollout_seqs", 64)),
        seed=seed,
        device=device,
    )

    wall_clock_sec = float(time.perf_counter() - t_start)
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / 1e6)
        if device.startswith("cuda")
        else 0.0
    )
    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU"

    metrics: dict[str, Any] = {
        "env": str(cfg["env"]),
        "seed": seed,
        "success_rate": success_rate,
        "rollout_drift": rollout_drift,
        "latent_diagnostics": latent_diagnostics,
        "planning_shortcut": planning_shortcut,
        "compute": {
            "wall_clock_sec": wall_clock_sec,
            "peak_vram_mb": peak_vram_mb,
            "param_count": param_count,
            "gpu_name": gpu_name,
        },
    }
    validate_eval_metrics(metrics)

    return record_run(
        exp_dir=output_dir,
        exp_id=str(cfg["exp_id"]),
        config=cfg,
        metrics=metrics,
        seed=seed,
        wall_clock_sec=wall_clock_sec,
        gpu_name=gpu_name,
        require_clean_git=bool(cfg.get("require_clean_git", False)),
        repo_root=root,
    )
