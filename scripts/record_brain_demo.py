"""Record a side-by-side Super Mario Bros + live 3D MCNS brain activation GIF & MP4."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-flywire-rl")

import numpy as np
import torch
from PIL import Image

from connectome import (
    MCNSExportConfig,
    export_mcns_subgraph,
    fetch_and_cache_roi_meshes,
)
from env import MarioConnectomeEnv, MarioEnvConfig, SensoryEncoderConfig
from model import ConnectomeGRNNConfig, ConnectomeGRNNPolicy, PPOConfig, RecurrentPPOTrainer
from visualizer import (
    BrainActivationVisualizer,
    DemoFrameData,
    MarioBrainCompositeRenderer,
    normalize_roi_timeseries,
    save_gif,
    save_mp4,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record a side-by-side Mario + 3D Drosophila MCNS brain activation GIF/MP4"
    )
    parser.add_argument("--dataset", default="male-cns:v1.0.1")
    parser.add_argument("--hemisphere", default="R", choices=["R", "L", "both"])
    parser.add_argument("--warmup-updates", type=int, default=14, help="Quick PPO updates before recording.")
    parser.add_argument("--warmup-steps", type=int, default=32, help="Steps per warm-up PPO update.")
    parser.add_argument("--candidate-rollouts", type=int, default=6, help="Candidate episodes to pick most active run.")
    parser.add_argument("--frames", type=int, default=96, help="Number of gameplay frames in GIF/video.")
    parser.add_argument("--fps", type=float, default=12.0, help="Output GIF/MP4 playback framerate.")
    parser.add_argument("--frame-skip", type=int, default=4, help="NES frames per connectome step.")
    parser.add_argument("--gif-out", type=Path, default=Path("assets/flywire_mario_brain.gif"))
    parser.add_argument("--mp4-out", type=Path, default=Path("outputs/flywire_mario_brain.mp4"))
    parser.add_argument("--contact-sheet", type=Path, default=Path("outputs/demo_contact_sheet.png"))
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def _record_episode_raw(
    env: MarioConnectomeEnv,
    policy: ConnectomeGRNNPolicy,
    device: torch.device,
    num_frames: int,
    viz_rois: list[str],
    seed: int,
) -> tuple[list[dict[str, Any]], float, int]:
    """Run one live connectome rollout and capture frames + genuine per-ROI neural transients."""
    torch.manual_seed(seed)
    policy.eval()

    obs, info = env.reset()
    h = policy.initial_state(1, device=device)
    # Settle recurrent state on initial frame so step 0 doesn't show a cold-start spike
    init_obs_t = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0).to(device)
    with torch.no_grad():
        for _ in range(2):
            _, _, h, _ = policy.forward_step(init_obs_t, h, prev_obs=init_obs_t)
    prev_obs_t: torch.Tensor | None = init_obs_t
    prev_reward = 0.0
    cum_reward = 0.0
    max_x = int(info.get("x_pos", 0))
    unique_actions: set[int] = set()
    records: list[dict[str, Any]] = []

    for step in range(num_frames + 2):
        assert env.last_rgb_frame is not None
        mario_rgb = env.last_rgb_frame.copy()
        eye_2d = env.encoder.encode_2d(mario_rgb)

        obs_t = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0).to(device)
        da_t = torch.tensor([[prev_reward]], dtype=torch.float32, device=device)
        with torch.no_grad():
            step_out = policy.act(
                obs_t,
                h,
                prev_obs=prev_obs_t,
                dopamine_signal=da_t,
                deterministic=False,
            )

        action = int(step_out["action"].item())
        unique_actions.add(action)
        next_obs, reward, terminated, truncated, step_info = env.step(action)
        cum_reward += float(reward)
        x_pos = int(step_info.get("x_pos", max_x))
        max_x = max(max_x, x_pos)

        # Combine instantaneous neural firing transient ||h_t - h_{t-1}|| and absolute state ||h_t||
        # (both directly computed from the real male-cns:v1.0.1 PyG MessagePassing + GRUCell)
        raw_state_roi = policy.aggregate_roi_activations(step_out["node_activity"])
        transient = step_out["node_transient"]
        raw_trans_roi = (
            policy.aggregate_roi_activations(transient)
            if transient is not None
            else raw_state_roi
        )
        combined_roi = {
            r: 0.75 * raw_trans_roi.get(r, 0.0) + 0.25 * raw_state_roi.get(r, 0.0)
            for r in viz_rois
        }

        records.append(
            {
                "step": step,
                "mario_rgb": mario_rgb,
                "eye_2d": eye_2d,
                "action": action,
                "reward": float(reward),
                "cumulative_reward": float(cum_reward),
                "x_pos": x_pos,
                "raw_roi": combined_roi,
                "raw_transient": raw_trans_roi,
            }
        )

        h = step_out["h_next"].detach()
        if terminated or truncated:
            next_obs, _ = env.reset()
            h = policy.initial_state(1, device=device)
            prev_obs_t = None
            prev_reward = 0.0
        else:
            prev_obs_t = obs_t
            prev_reward = float(reward)
        obs = next_obs

    # Trim the first 2 cold-start steps (8 NES frames) so frame 0 starts in natural steady-state dynamics
    if len(records) > num_frames:
        records = records[-num_frames:]
        for idx, rec in enumerate(records):
            rec["step"] = idx

    # Favor episodes where Mario travels far, jumps, and stays alive for rich visual variety
    score = float(max_x) + 12.0 * len(unique_actions) + 0.5 * cum_reward
    return records, score, max_x


def _save_contact_sheet(frames_rgb: list[np.ndarray], out_path: Path, count: int = 6) -> Path:
    """Save a 2x3 visual inspection sheet spanning the recorded clip."""
    idxs = np.linspace(0, len(frames_rgb) - 1, min(count, len(frames_rgb)), dtype=int)
    thumbs = [Image.fromarray(frames_rgb[i]).resize((520, 270), Image.Resampling.LANCZOS) for i in idxs]
    cols = 2
    rows = math.ceil(len(thumbs) / cols)
    sheet = Image.new("RGB", (cols * 520, rows * 270), (13, 17, 23))
    for i, thumb in enumerate(thumbs):
        r, c = divmod(i, cols)
        sheet.paste(thumb, (c * 520, r * 270))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    export_cfg = MCNSExportConfig(dataset=args.dataset, hemisphere=args.hemisphere)
    graph = export_mcns_subgraph(export_cfg, force_refresh=False)
    viz_rois = list(graph.metadata.get("top_viz_rois") or graph.roi_names[:14])
    roi_meshes = fetch_and_cache_roi_meshes(viz_rois, export_cfg, force_refresh=False)
    pyg_data = graph.to_pyg_data()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = MarioConnectomeEnv(
        num_afferents=int(pyg_data.afferent_idx.numel()),
        config=MarioEnvConfig(
            env_id="SuperMarioBros-v0",
            frame_skip=args.frame_skip,
            sensory=SensoryEncoderConfig(grid_height=28, grid_width=28, sampling_mode="grid"),
        ),
    )

    policy = ConnectomeGRNNPolicy(
        pyg_data,
        num_actions=env.num_actions,
        config=ConnectomeGRNNConfig(
            hidden_dim=32,
            num_propagation_steps=3,
            plasticity_mode="selective",
        ),
    ).to(device)
    trainer = RecurrentPPOTrainer(
        policy,
        config=PPOConfig(learning_rate=6e-4, ppo_epochs=3, entropy_coef=0.02),
        device=device,
    )

    print(
        f"[1/4] Warm-up PPO training on {device} ({args.warmup_updates} updates × {args.warmup_steps} steps)..."
    )
    obs, _ = env.reset()
    h = policy.initial_state(1, device=device)
    for upd in range(args.warmup_updates):
        batch, obs, h = trainer.collect_rollout(env, num_steps=args.warmup_steps, obs=obs, h_state=h)
        metrics = trainer.update(batch)
        if (upd + 1) % max(1, args.warmup_updates // 4) == 0 or upd == args.warmup_updates - 1:
            print(
                f"      update {upd + 1:02d}/{args.warmup_updates}: "
                f"reward={metrics['total_reward']:+6.1f}, entropy={metrics['entropy']:.3f}, "
                f"plastic_grad={metrics['plastic_grad_norm']:.3e}"
            )

    print(f"[2/4] Recording candidate connectome rollouts ({args.frames} frames each)...")
    best_records: list[dict[str, Any]] | None = None
    best_score = -1e9
    best_x = 0
    for c_idx in range(max(1, args.candidate_rollouts)):
        recs, score, max_x = _record_episode_raw(
            env,
            policy,
            device,
            args.frames,
            sorted(roi_meshes.keys()),
            seed=args.seed + 101 * c_idx,
        )
        print(f"      candidate {c_idx + 1}: max_x={max_x}, score={score:.1f}")
        if score > best_score:
            best_score = score
            best_records = recs
            best_x = max_x
    env.close()
    assert best_records is not None

    # Normalize each ROI's episode neural dynamics (calcium-imaging ΔF/F style)
    raw_series = [r["raw_roi"] for r in best_records]
    norm_series = normalize_roi_timeseries(raw_series, smooth_alpha=0.42, low_pct=8.0, high_pct=94.0)

    # Report real per-ROI temporal variance
    roi_stds = {
        r: float(np.std([f[r] for f in norm_series])) for r in sorted(roi_meshes.keys())
    }
    print(
        f"[3/4] Rendering {len(best_records)} side-by-side 3D brain + Mario frames "
        f"(best max_x={best_x}, mean ROI normalized std={np.mean(list(roi_stds.values())):.3f})..."
    )

    viz = BrainActivationVisualizer(roi_meshes, cmap="plasma", opacity=0.90)
    composer = MarioBrainCompositeRenderer(
        width=1040,
        height=540,
        dataset_label=graph.dataset,
        num_nodes=graph.num_nodes,
        num_edges=graph.num_edges,
    )

    composite_frames: list[np.ndarray] = []
    viz.open_offscreen(
        initial_activations=norm_series[0],
        window_size=(520, 480),
        vmin=0.0,
        vmax=1.0,
        show_labels=True,
        label_values=False,
    )
    try:
        total = len(best_records)
        for i, rec in enumerate(best_records):
            # Seamless sinusoidal 3D orbit so the GIF loops smoothly without camera jumps
            az_offset = 16.0 * math.sin(2.0 * math.pi * i / max(total, 1))
            brain_rgb = viz.render_frame_rgb(
                norm_series[i],
                vmin=0.0,
                vmax=1.0,
                azimuth_offset=az_offset,
            )
            frame_data = DemoFrameData(
                step=rec["step"],
                mario_rgb=rec["mario_rgb"],
                eye_grid_2d=rec["eye_2d"],
                action=rec["action"],
                reward=rec["reward"],
                cumulative_reward=rec["cumulative_reward"],
                x_pos=rec["x_pos"],
                roi_norm=norm_series[i],
            )
            composite_frames.append(composer.compose_frame(frame_data, brain_rgb))
    finally:
        viz.close()

    gif_path = save_gif(composite_frames, args.gif_out, fps=args.fps, max_colors=128)
    mp4_path = save_mp4(composite_frames, args.mp4_out, fps=args.fps)
    sheet_path = _save_contact_sheet(composite_frames, args.contact_sheet, count=6)

    gif_mb = gif_path.stat().st_size / (1024 * 1024)
    mp4_mb = mp4_path.stat().st_size / (1024 * 1024)
    print(f"[4/4] Saved README GIF:      {gif_path} ({gif_mb:.2f} MiB)")
    print(f"      Saved MP4 video:       {mp4_path} ({mp4_mb:.2f} MiB)")
    print(f"      Saved contact sheet:   {sheet_path}")


if __name__ == "__main__":
    main()
