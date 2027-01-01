"""Automated tests covering the FlyWire-RL end-to-end vertical slice."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from connectome import (
    ConnectomeGraph,
    build_synthetic_connectome,
    build_synthetic_roi_meshes,
)
from env import MarioConnectomeEnv, MarioEnvConfig, OmmatidiaSensoryEncoder, SensoryEncoderConfig
from model import ConnectomeGRNNConfig, ConnectomeGRNNPolicy, PPOConfig, RecurrentPPOTrainer
from visualizer import (
    BrainActivationVisualizer,
    DemoFrameData,
    MarioBrainCompositeRenderer,
    normalize_roi_timeseries,
    save_gif,
)


def test_connectome_schema_roundtrip_and_pyg_conversion(tmp_path: Path) -> None:
    graph = build_synthetic_connectome(num_afferents=24, num_intrinsic=32, num_efferents=8, seed=7)
    saved = graph.save(tmp_path / "graph.pt")
    loaded = ConnectomeGraph.load(saved)

    assert loaded.num_nodes == graph.num_nodes == 64
    assert loaded.num_edges == graph.num_edges
    assert loaded.role_counts() == {"afferent": 24, "intrinsic": 32, "efferent": 8}

    data = loaded.to_pyg_data()
    assert data.x.shape == (64, 6)
    assert data.edge_index.shape == (2, graph.num_edges)
    assert data.edge_weight.shape == (graph.num_edges,)
    assert data.edge_plastic_mask.dtype == torch.bool
    assert int(data.afferent_idx.numel()) == 24
    assert int(data.efferent_idx.numel()) == 8
    assert torch.isfinite(data.edge_weight).all()


@pytest.mark.parametrize("sampling_mode", ["grid", "hex"])
def test_sensory_encoder_grid_and_hex(sampling_mode: str) -> None:
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, size=(240, 256, 3), dtype=np.uint8)
    encoder = OmmatidiaSensoryEncoder(
        num_afferents=64,
        config=SensoryEncoderConfig(grid_height=28, grid_width=28, sampling_mode=sampling_mode),
    )
    vec = encoder.encode(frame)
    assert vec.shape == (64,)
    assert vec.dtype == np.float32
    assert float(vec.min()) >= 0.0 and float(vec.max()) <= 1.0


def test_connectome_grnn_selective_plasticity_gradient_mask() -> None:
    graph = build_synthetic_connectome(num_afferents=16, num_intrinsic=24, num_efferents=8, seed=3)
    data = graph.to_pyg_data()
    assert bool(data.edge_plastic_mask.any().item())
    assert bool((~data.edge_plastic_mask).any().item())

    policy = ConnectomeGRNNPolicy(
        data,
        num_actions=7,
        config=ConnectomeGRNNConfig(hidden_dim=16, num_propagation_steps=3, plasticity_mode="selective"),
    )
    obs = torch.rand(2, 16)
    logits, value, h_next, node_act = policy.forward_step(obs)
    assert logits.shape == (2, 7)
    assert value.shape == (2,)
    assert h_next.shape == (2, graph.num_nodes, 16)
    assert node_act.shape == (2, graph.num_nodes)

    loss = logits.pow(2).mean() + value.pow(2).mean()
    loss.backward()

    grad = policy.plastic_edge_delta.grad
    assert grad is not None
    non_plastic_grad = grad[~data.edge_plastic_mask]
    plastic_grad = grad[data.edge_plastic_mask]
    assert torch.allclose(non_plastic_grad, torch.zeros_like(non_plastic_grad))
    assert float(plastic_grad.abs().sum().item()) > 0.0

    roi_acts = policy.aggregate_roi_activations(node_act)
    assert set(roi_acts.keys()) == set(graph.roi_names)
    assert all(np.isfinite(v) for v in roi_acts.values())


def test_end_to_end_mario_ppo_and_pyvista_render(tmp_path: Path) -> None:
    graph = build_synthetic_connectome(num_afferents=32, num_intrinsic=40, num_efferents=12, seed=11)
    data = graph.to_pyg_data()
    meshes = build_synthetic_roi_meshes(graph.roi_names)

    env = MarioConnectomeEnv(
        num_afferents=int(data.afferent_idx.numel()),
        config=MarioEnvConfig(frame_skip=2),
    )
    try:
        policy = ConnectomeGRNNPolicy(
            data,
            num_actions=env.num_actions,
            config=ConnectomeGRNNConfig(hidden_dim=16, num_propagation_steps=2),
        )
        trainer = RecurrentPPOTrainer(policy, config=PPOConfig(ppo_epochs=1), device="cpu")
        batch, _, _ = trainer.collect_rollout(env, num_steps=4)
        metrics = trainer.update(batch)
    finally:
        env.close()

    assert np.isfinite(metrics["total_loss"])
    assert np.isfinite(metrics["policy_loss"])
    assert np.isfinite(metrics["value_loss"])
    assert metrics["non_plastic_grad_norm"] == pytest.approx(0.0, abs=1e-7)

    viz = BrainActivationVisualizer(meshes, cmap="inferno")
    out_img, arr = viz.render_static(
        batch.mean_roi_activations,
        output_path=tmp_path / "brain_test.png",
        window_size=(400, 300),
    )
    assert out_img.exists()
    assert arr.shape[:2] == (300, 400)
    assert int(arr.std()) > 0


def test_dynamic_roi_coloring_and_gif_export(tmp_path: Path) -> None:
    graph = build_synthetic_connectome(num_afferents=16, num_intrinsic=24, num_efferents=8, seed=5)
    meshes = build_synthetic_roi_meshes(graph.roi_names)

    raw_series = [
        {roi: 0.1 + 0.8 * ((t + i) % 3 == 0) for i, roi in enumerate(graph.roi_names)}
        for t in range(4)
    ]
    norm_series = normalize_roi_timeseries(raw_series, smooth_alpha=0.8)
    assert len(norm_series) == 4

    viz = BrainActivationVisualizer(meshes, cmap="plasma")
    composer = MarioBrainCompositeRenderer(
        width=640,
        height=360,
        dataset_label="synthetic-mcns",
        num_nodes=graph.num_nodes,
        num_edges=graph.num_edges,
    )
    viz.open_offscreen(initial_activations=norm_series[0], window_size=(320, 280), show_labels=False)
    try:
        brain_f0 = viz.render_frame_rgb(norm_series[0], vmin=0.0, vmax=1.0, azimuth_offset=0.0)
        brain_f1 = viz.render_frame_rgb(norm_series[1], vmin=0.0, vmax=1.0, azimuth_offset=5.0)
    finally:
        viz.close()

    # Confirm per-frame colors actually change on the persistent VTK plotter
    assert not np.array_equal(brain_f0, brain_f1)

    dummy_mario = np.full((240, 256, 3), 120, dtype=np.uint8)
    dummy_eye = np.linspace(0.0, 1.0, 28 * 28, dtype=np.float32).reshape(28, 28)
    comp0 = composer.compose_frame(
        DemoFrameData(0, dummy_mario, dummy_eye, 2, 1.0, 1.0, 40, norm_series[0]),
        brain_f0,
    )
    comp1 = composer.compose_frame(
        DemoFrameData(1, dummy_mario, dummy_eye, 1, 2.0, 3.0, 52, norm_series[1]),
        brain_f1,
    )
    assert comp0.shape == (360, 640, 3)

    gif_path = save_gif([comp0, comp1], tmp_path / "demo.gif", fps=10.0)
    assert gif_path.exists()
    assert gif_path.stat().st_size > 1000
