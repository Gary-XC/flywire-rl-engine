"""Deterministic synthetic connectome & 3D ROI meshes for offline unit testing."""

from __future__ import annotations

import numpy as np
import pyvista as pv

from connectome.schema import (
    ROLE_AFFERENT,
    ROLE_EFFERENT,
    ROLE_INTRINSIC,
    ConnectomeGraph,
)


SYNTHETIC_ROIS: dict[str, tuple[tuple[float, float, float], float]] = {
    "ME(R)": ((3.2, 0.0, 0.5), 1.0),
    "LO(R)": ((2.0, 0.0, 0.4), 0.85),
    "MB(R)": ((0.8, 0.7, 0.8), 0.8),
    "EB": ((0.0, 0.0, 0.6), 0.65),
    "FB": ((0.0, -0.3, 1.2), 0.75),
    "GNG": ((0.0, 0.2, -0.7), 0.85),
    "T1(R)": ((0.5, 0.0, -2.3), 1.0),
}


def build_synthetic_connectome(
    num_afferents: int = 48,
    num_intrinsic: int = 64,
    num_efferents: int = 16,
    seed: int = 42,
) -> ConnectomeGraph:
    """Create a small directed Optic Lobe -> Central Brain/MB -> VNC test connectome."""
    rng = np.random.default_rng(seed)
    n_total = num_afferents + num_intrinsic + num_efferents

    body_ids = [100_000 + i for i in range(n_total)]
    node_roles: list[str] = []
    node_types: list[str] = []
    node_primary_roi: list[str] = []
    node_nt: list[str] = []

    aff_rois = ["ME(R)", "LO(R)"]
    int_rois = ["MB(R)", "EB", "FB", "GNG"]
    eff_rois = ["GNG", "T1(R)"]

    for i in range(num_afferents):
        node_roles.append(ROLE_AFFERENT)
        node_types.append(f"LC_syn_{i % 6}")
        node_primary_roi.append(aff_rois[0] if i < num_afferents // 2 else aff_rois[1])
        node_nt.append("acetylcholine")

    for i in range(num_intrinsic):
        node_roles.append(ROLE_INTRINSIC)
        roi = int_rois[i % len(int_rois)]
        node_types.append("KC_syn" if roi == "MB(R)" else f"CX_syn_{i % 4}")
        node_primary_roi.append(roi)
        node_nt.append("acetylcholine" if i % 3 != 0 else "gaba")

    for i in range(num_efferents):
        node_roles.append(ROLE_EFFERENT)
        node_types.append(f"DN_syn_{i % 4}")
        node_primary_roi.append(eff_rois[i % len(eff_rois)])
        node_nt.append("acetylcholine" if i % 4 != 0 else "glutamate")

    edges_src: list[int] = []
    edges_dst: list[int] = []
    edges_w: list[float] = []
    edges_plastic: list[bool] = []

    int_start = num_afferents
    eff_start = num_afferents + num_intrinsic

    # Feedforward Optic Lobe -> Central Brain/MB synapses
    for s in range(num_afferents):
        targets = rng.choice(np.arange(int_start, eff_start), size=min(4, num_intrinsic), replace=False)
        for d in targets:
            edges_src.append(s)
            edges_dst.append(int(d))
            edges_w.append(float(rng.integers(3, 35)))
            edges_plastic.append(node_primary_roi[int(d)] == "MB(R)")

    # Recurrent Central Brain / Mushroom Body synapses (MB synapses marked plastic)
    for s in range(int_start, eff_start):
        targets = rng.choice(np.arange(int_start, eff_start), size=min(5, num_intrinsic), replace=False)
        for d in targets:
            if int(d) == s:
                continue
            edges_src.append(s)
            edges_dst.append(int(d))
            edges_w.append(float(rng.integers(2, 40)))
            is_mb = node_primary_roi[s] == "MB(R)" or node_primary_roi[int(d)] == "MB(R)"
            edges_plastic.append(is_mb)

        # Projection to descending / VNC motor efferents
        eff_targets = rng.choice(np.arange(eff_start, n_total), size=min(2, num_efferents), replace=False)
        for d in eff_targets:
            edges_src.append(s)
            edges_dst.append(int(d))
            edges_w.append(float(rng.integers(4, 30)))
            edges_plastic.append(node_primary_roi[s] == "MB(R)")

    # Local VNC feedback among efferents
    for s in range(eff_start, n_total):
        targets = rng.choice(np.arange(eff_start, n_total), size=min(2, num_efferents), replace=False)
        for d in targets:
            if int(d) == s:
                continue
            edges_src.append(s)
            edges_dst.append(int(d))
            edges_w.append(float(rng.integers(2, 15)))
            edges_plastic.append(False)

    edge_index = np.array([edges_src, edges_dst], dtype=np.int64)
    edge_weight = np.array(edges_w, dtype=np.float32)
    edge_plastic_mask = np.array(edges_plastic, dtype=bool)

    node_pre = np.zeros(n_total, dtype=np.float32)
    node_post = np.zeros(n_total, dtype=np.float32)
    np.add.at(node_pre, edge_index[0], edge_weight)
    np.add.at(node_post, edge_index[1], edge_weight)

    return ConnectomeGraph(
        dataset="synthetic-mcns",
        body_ids=body_ids,
        node_types=node_types,
        node_roles=node_roles,
        node_primary_roi=node_primary_roi,
        node_nt=node_nt,
        node_pre=node_pre,
        node_post=node_post,
        edge_index=edge_index,
        edge_weight=edge_weight,
        edge_plastic_mask=edge_plastic_mask,
        roi_names=sorted(SYNTHETIC_ROIS.keys()),
        metadata={"synthetic": True, "seed": seed},
    )


def build_synthetic_roi_meshes(roi_names: list[str] | None = None) -> dict[str, pv.PolyData]:
    """Generate clean placeholder 3D ROI spheres arranged anatomically for offline tests."""
    names = roi_names or list(SYNTHETIC_ROIS.keys())
    meshes: dict[str, pv.PolyData] = {}
    for idx, name in enumerate(names):
        if name in SYNTHETIC_ROIS:
            center, radius = SYNTHETIC_ROIS[name]
        else:
            angle = 2.0 * np.pi * idx / max(len(names), 1)
            center = (2.0 * np.cos(angle), 2.0 * np.sin(angle), 0.0)
            radius = 0.6
        meshes[name] = pv.Sphere(radius=radius, center=center, theta_resolution=24, phi_resolution=24)
    return meshes
