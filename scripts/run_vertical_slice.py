"""End-to-end thin vertical slice for FlyWire-RL (MCNS Connectome -> Mario -> PPO -> 3D Brain).

Pipeline verified by this script:
  1. Load (or export via live neuPrint) a connected `male-cns:v1.0.1` visuomotor ROI subgraph.
  2. Convert the biological subgraph into a PyTorch Geometric `Data` object.
  3. Wrap `SuperMarioBros-v0` (`SIMPLE_MOVEMENT`) with the ommatidial photoreceptor encoder.
  4. Run a recurrent PPO rollout + optimization step through `ConnectomeGRNNPolicy` (on GPU if available).
  5. Capture per-ROI brain activations and render a static 3D PyVista visualization on real MCNS ROI meshes.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-flywire-rl")

import torch

from connectome import (
    MCNSExportConfig,
    build_synthetic_connectome,
    build_synthetic_roi_meshes,
    export_mcns_subgraph,
    fetch_and_cache_roi_meshes,
)
from env import MarioConnectomeEnv, MarioEnvConfig, SensoryEncoderConfig
from model import ConnectomeGRNNConfig, ConnectomeGRNNPolicy, PPOConfig, RecurrentPPOTrainer
from visualizer import BrainActivationVisualizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FlyWire-RL end-to-end vertical slice")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use offline synthetic connectome & meshes instead of live/cached MCNS.",
    )
    parser.add_argument(
        "--refresh-connectome",
        action="store_true",
        help="Force re-export of the MCNS subgraph and 3D ROI meshes from neuPrint.",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Only export & cache the live MCNS subgraph and 3D ROI meshes, then exit.",
    )
    parser.add_argument("--dataset", default="male-cns:v1.0.1", help="neuPrint dataset ID.")
    parser.add_argument("--hemisphere", default="R", choices=["R", "L", "both"])
    parser.add_argument("--rollout-steps", type=int, default=16, help="PPO rollout steps.")
    parser.add_argument("--ppo-epochs", type=int, default=2, help="PPO optimization epochs.")
    parser.add_argument("--hidden-dim", type=int, default=32, help="GRNN hidden width.")
    parser.add_argument("--prop-steps", type=int, default=3, help="Synaptic ticks per step.")
    parser.add_argument(
        "--plasticity",
        default="selective",
        choices=["selective", "all_synapses", "frozen"],
        help="Synaptic plasticity mode.",
    )
    parser.add_argument(
        "--sampling",
        default="grid",
        choices=["grid", "hex"],
        help="Photoreceptor frame sampling lattice.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    # 1. Connectome subgraph + 3D ROI meshes
    if args.synthetic:
        graph = build_synthetic_connectome(seed=args.seed)
        viz_rois = list(graph.roi_names)
        roi_meshes = build_synthetic_roi_meshes(viz_rois)
    else:
        export_cfg = MCNSExportConfig(dataset=args.dataset, hemisphere=args.hemisphere)
        graph = export_mcns_subgraph(export_cfg, force_refresh=args.refresh_connectome)
        viz_rois = list(graph.metadata.get("top_viz_rois") or graph.roi_names[:14])
        roi_meshes = fetch_and_cache_roi_meshes(
            viz_rois,
            export_cfg,
            force_refresh=args.refresh_connectome,
        )

    pyg_data = graph.to_pyg_data()
    print(
        f"[1/5] Connectome ready ({graph.dataset}): "
        f"nodes={graph.num_nodes} {graph.role_counts()}, "
        f"edges={graph.num_edges} (plastic={int(graph.edge_plastic_mask.sum())}), "
        f"ROIs={len(graph.roi_names)}, meshes={len(roi_meshes)}"
    )
    if "reachability" in graph.metadata:
        print(f"      Biological reachability: {graph.metadata['reachability']}")

    if args.export_only:
        print("Export-only mode complete; cached subgraph and ROI meshes ready for offline runs.")
        return

    # 2. Mario environment + photoreceptor encoder
    env_cfg = MarioEnvConfig(
        env_id="SuperMarioBros-v0",
        frame_skip=4,
        sensory=SensoryEncoderConfig(grid_height=28, grid_width=28, sampling_mode=args.sampling),
    )
    env = MarioConnectomeEnv(num_afferents=int(pyg_data.afferent_idx.numel()), config=env_cfg)
    obs, reset_info = env.reset()
    print(
        f"[2/5] Mario env ready ({env_cfg.env_id}, sampling={args.sampling}): "
        f"encoded_obs={obs.shape}, actions={env.num_actions}, start_x={reset_info.get('x_pos')}"
    )

    # 3. Connectome Graph RNN policy on GPU (or CPU fallback)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy_cfg = ConnectomeGRNNConfig(
        hidden_dim=args.hidden_dim,
        num_propagation_steps=args.prop_steps,
        plasticity_mode=args.plasticity,
    )
    policy = ConnectomeGRNNPolicy(pyg_data, num_actions=env.num_actions, config=policy_cfg).to(device)
    trainer = RecurrentPPOTrainer(
        policy,
        config=PPOConfig(ppo_epochs=args.ppo_epochs),
        device=device,
    )
    trainable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(
        f"[3/5] ConnectomeGRNNPolicy on {device}: "
        f"trainable_params={trainable_params:,}, plasticity={args.plasticity}"
    )

    # 4. Dummy PPO rollout + 1 optimization update
    batch, _, _ = trainer.collect_rollout(env, num_steps=args.rollout_steps, obs=obs)
    metrics = trainer.update(batch)
    env.close()
    print(
        f"[4/5] PPO rollout ({args.rollout_steps} steps) + update done: "
        f"total_loss={metrics['total_loss']:.4f}, policy_loss={metrics['policy_loss']:.4f}, "
        f"value_loss={metrics['value_loss']:.4f}, entropy={metrics['entropy']:.4f}, "
        f"plastic_grad={metrics['plastic_grad_norm']:.4e}, "
        f"non_plastic_grad={metrics['non_plastic_grad_norm']:.4e}"
    )

    # 5. Static 3D ROI activation render via PyVista
    args.output_dir.mkdir(parents=True, exist_ok=True)
    viz = BrainActivationVisualizer(roi_meshes, cmap="plasma")
    img_path = args.output_dir / "vertical_slice_brain.png"
    out_img, arr = viz.render_static(
        batch.mean_roi_activations,
        output_path=img_path,
        title=f"{graph.dataset} — Mario Vertical Slice ({args.rollout_steps} steps)",
    )
    print(f"[5/5] 3D ROI activation render saved to {out_img} (shape={arr.shape})")

    summary = {
        "dataset": graph.dataset,
        "device": str(device),
        "num_nodes": graph.num_nodes,
        "role_counts": graph.role_counts(),
        "num_edges": graph.num_edges,
        "plastic_edges": int(graph.edge_plastic_mask.sum()),
        "reachability": graph.metadata.get("reachability"),
        "rendered_rois": sorted(roi_meshes.keys()),
        "mean_roi_activations": {
            k: round(v, 5) for k, v in sorted(batch.mean_roi_activations.items())
        },
        "ppo_metrics": {k: round(v, 6) for k, v in metrics.items()},
        "image_path": str(out_img),
    }
    summary_path = args.output_dir / "vertical_slice_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"      Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
