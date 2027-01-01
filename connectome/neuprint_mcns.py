"""Live Janelia neuPrint MCNS (`male-cns:v1.0.1`) subgraph & 3D ROI mesh exporter."""

from __future__ import annotations

import json
import os
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import navis.interfaces.neuprint as neu
import numpy as np
import pandas as pd
import pyvista as pv
from dotenv import load_dotenv
from neuprint import Client, fetch_primary_rois

from connectome.schema import (
    ROLE_AFFERENT,
    ROLE_EFFERENT,
    ROLE_INTRINSIC,
    ConnectomeGraph,
)


def navis_or_trimesh_to_pyvista(mesh: Any) -> pv.PolyData:
    """Convert a `navis.Volume`, `trimesh.Trimesh`, or `pv.PolyData` into `pv.PolyData`."""
    if isinstance(mesh, pv.PolyData):
        return mesh.copy()

    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"Expected triangular faces (F, 3), got shape {faces.shape}")

    n_faces = faces.shape[0]
    pv_faces = np.hstack([np.full((n_faces, 1), 3, dtype=np.int64), faces]).ravel()
    return pv.PolyData(vertices, pv_faces)


def save_roi_meshes(meshes: dict[str, pv.PolyData], directory: str | Path) -> Path:
    """Save a dictionary of ROI `PolyData` meshes to `.vtp` files."""
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    for roi_name, mesh in meshes.items():
        safe_name = roi_name.replace("/", "_").replace(" ", "_")
        mesh.save(str(out_dir / f"{safe_name}.vtp"))
    return out_dir


def load_roi_meshes(
    directory: str | Path,
    roi_names: list[str] | None = None,
) -> dict[str, pv.PolyData]:
    """Load cached `.vtp` or `.ply` ROI meshes from a directory."""
    in_dir = Path(directory)
    if not in_dir.exists():
        return {}

    meshes: dict[str, pv.PolyData] = {}
    if roi_names is not None:
        for roi in roi_names:
            safe_name = roi.replace("/", "_").replace(" ", "_")
            for ext in (".vtp", ".ply"):
                candidate = in_dir / f"{safe_name}{ext}"
                if candidate.exists():
                    meshes[roi] = pv.read(str(candidate))
                    break
    else:
        for file_path in sorted(in_dir.glob("*.vtp")):
            meshes[file_path.stem] = pv.read(str(file_path))
    return meshes


DEFAULT_NEUPRINT_SERVER = "https://neuprint.janelia.org"
DEFAULT_MCNS_DATASET = "male-cns:v1.0.1"

PLASTIC_CLASSES = {"Kenyon_Cell", "MBON", "DAN"}
MB_PRIMARY_ROI_PREFIXES = ("CA(", "PED(", "aL(", "bL(", "gL(", "a'L(", "b'L(", "MB(")
OPTIC_PRIMARY_ROIS = ("LO(R)", "LOP(R)", "ME(R)", "AME(R)", "LO(L)", "LOP(L)", "ME(L)", "AME(L)")
CX_PRIMARY_ROIS = ("EB", "FB", "PB", "NO")
VNC_PRIMARY_ROIS = (
    "LegNp(T1)(R)",
    "LegNp(T2)(R)",
    "LegNp(T3)(R)",
    "LegNp(T1)(L)",
    "LegNp(T2)(L)",
    "LegNp(T3)(L)",
    "WTct(UTct-T2)(R)",
    "NTct(UTct-T1)(R)",
    "HTct(UTct-T3)(R)",
    "WTct(UTct-T2)(L)",
    "NTct(UTct-T1)(L)",
    "HTct(UTct-T3)(L)",
    "ANm",
    "IntTct",
    "LTct",
)


@dataclass(frozen=True)
class MCNSExportConfig:
    """Scoping configuration for extracting a compact visuomotor MCNS subgraph."""

    server: str = DEFAULT_NEUPRINT_SERVER
    dataset: str = DEFAULT_MCNS_DATASET
    hemisphere: str = "R"  # "R", "L", or "both"
    max_afferents: int = 160
    max_mb_intrinsic: int = 120
    max_cx_intrinsic: int = 80
    max_bridge_intrinsic: int = 140
    max_descending_efferents: int = 64
    max_vnc_motor_efferents: int = 32
    min_synapse_weight: int = 3
    max_visualization_rois: int = 14
    cache_dir: Path = Path("data/cache")

    @property
    def dataset_slug(self) -> str:
        return self.dataset.replace(":", "_").replace("/", "_")

    @property
    def graph_cache_path(self) -> Path:
        return self.cache_dir / f"{self.dataset_slug}_visuomotor_{self.hemisphere.lower()}.pt"

    @property
    def mesh_cache_dir(self) -> Path:
        return self.cache_dir / "meshes" / self.dataset_slug


def create_neuprint_client(
    server: str = DEFAULT_NEUPRINT_SERVER,
    dataset: str = DEFAULT_MCNS_DATASET,
    token: str | None = None,
) -> Client:
    """Authenticate a Janelia neuPrint client using `.env` or an explicit token."""
    load_dotenv()
    resolved_token = (token or os.environ.get("NEUPRINT_APPLICATION_CREDENTIALS", "")).strip()
    if not resolved_token:
        raise RuntimeError(
            "Missing NEUPRINT_APPLICATION_CREDENTIALS. Add your Janelia neuPrint auth token to .env."
        )
    return Client(server, dataset=dataset, token=resolved_token, progress=False)


def _side_filter_clause(hemisphere: str, alias: str = "n") -> str:
    hemi = hemisphere.upper()
    if hemi in ("R", "L"):
        return f"({alias}.somaSide = '{hemi}' OR {alias}.rootSide = '{hemi}' OR {alias}.somaSide IS NULL)"
    return "true"


def _parse_roi_info(raw_roi_info: Any) -> dict[str, dict[str, float]]:
    if not raw_roi_info:
        return {}
    if isinstance(raw_roi_info, dict):
        return raw_roi_info
    if isinstance(raw_roi_info, str):
        try:
            parsed = json.loads(raw_roi_info)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _select_primary_roi(
    roi_info: dict[str, dict[str, float]],
    primary_roi_set: set[str],
    role: str,
    cell_class: str,
) -> str:
    """Choose the dominant anatomically meaningful primary ROI for a neuron."""
    scored: dict[str, tuple[float, float]] = {}
    for roi, stats in roi_info.items():
        if roi not in primary_roi_set:
            continue
        if roi.endswith("-unspecified") or "-unspecified(" in roi:
            continue
        if not isinstance(stats, dict):
            continue
        pre = float(stats.get("pre", 0) or 0)
        post = float(stats.get("post", 0) or 0)
        total = pre + post
        if total > 0:
            scored[roi] = (total, post)

    if not scored:
        return "UNKNOWN"

    # Prefer anatomical domain ROI when strongly represented (keeps 3D viz interpretable)
    if role == ROLE_AFFERENT:
        optic_hits = {r: v for r, v in scored.items() if r in OPTIC_PRIMARY_ROIS}
        if optic_hits:
            return max(optic_hits.items(), key=lambda kv: kv[1][0])[0]

    if cell_class in PLASTIC_CLASSES:
        mb_hits = {r: v for r, v in scored.items() if r.startswith(MB_PRIMARY_ROI_PREFIXES)}
        if mb_hits:
            return max(mb_hits.items(), key=lambda kv: kv[1][0])[0]

    if cell_class == "CX":
        cx_hits = {r: v for r, v in scored.items() if r in CX_PRIMARY_ROIS}
        if cx_hits:
            return max(cx_hits.items(), key=lambda kv: kv[1][0])[0]

    if role == ROLE_EFFERENT:
        vnc_hits = {r: v for r, v in scored.items() if r in VNC_PRIMARY_ROIS or r == "GNG"}
        if vnc_hits:
            return max(vnc_hits.items(), key=lambda kv: kv[1][0])[0]

    return max(scored.items(), key=lambda kv: kv[1][0])[0]


def _shortest_hop_reachability(
    num_nodes: int,
    edge_index: np.ndarray,
    afferent_indices: list[int],
    efferent_indices: list[int],
) -> dict[str, Any]:
    """Verify directed biological connectivity from visual afferents to motor efferents."""
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    for u, v in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        adj[u].append(v)

    dist = [-1] * num_nodes
    q: deque[int] = deque()
    for a in afferent_indices:
        dist[a] = 0
        q.append(a)

    while q:
        curr = q.popleft()
        for nxt in adj[curr]:
            if dist[nxt] == -1:
                dist[nxt] = dist[curr] + 1
                q.append(nxt)

    eff_dists = [dist[e] for e in efferent_indices if dist[e] >= 0]
    return {
        "reachable_nodes_from_afferents": sum(1 for d in dist if d >= 0),
        "reachable_efferents_from_afferents": len(eff_dists),
        "total_efferents": len(efferent_indices),
        "min_afferent_to_efferent_hops": int(min(eff_dists)) if eff_dists else None,
        "median_afferent_to_efferent_hops": float(np.median(eff_dists)) if eff_dists else None,
    }


def export_mcns_subgraph(
    config: MCNSExportConfig | None = None,
    *,
    client: Client | None = None,
    force_refresh: bool = False,
) -> ConnectomeGraph:
    """Extract and cache a connected Optic Lobe -> Central Brain/MB/CX -> VNC MCNS subgraph."""
    cfg = config or MCNSExportConfig()
    if not force_refresh and cfg.graph_cache_path.exists():
        return ConnectomeGraph.load(cfg.graph_cache_path)

    cli = client or create_neuprint_client(server=cfg.server, dataset=cfg.dataset)
    primary_rois = set(fetch_primary_rois(client=cli))
    side_clause = _side_filter_clause(cfg.hemisphere, "n")

    # 1. Visual afferents: Optic Lobe -> Central Brain visual_projection neurons (e.g. LC/LPC/LPLC)
    optic_roi = f"`LO({cfg.hemisphere.upper()})`" if cfg.hemisphere.upper() in ("R", "L") else "`LO(R)`"
    aff_df = cli.fetch_custom(
        f"""
        MATCH (n:Neuron)
        WHERE n.status = 'Traced'
          AND n.superclass = 'visual_projection'
          AND {side_clause}
          AND n.{optic_roi} = true
          AND n.pre > 20
        RETURN n.bodyId AS bodyId, n.type AS type, n.superclass AS superclass,
               n.class AS cell_class, n.consensusNt AS consensusNt, n.predictedNt AS predictedNt,
               n.pre AS pre, n.post AS post, n.roiInfo AS roiInfo
        ORDER BY (n.pre + n.post) DESC
        LIMIT {int(cfg.max_afferents)}
        """
    )
    aff_ids = [int(x) for x in aff_df["bodyId"].tolist()]
    if not aff_ids:
        raise RuntimeError(f"No visual_projection afferent neurons found in {cfg.dataset}")

    # 2. Descending motor-command efferents most strongly downstream of visual + central circuits
    #    First pull descending neurons receiving direct or 2-hop visual drive, then top DNs overall.
    dn_df = cli.fetch_custom(
        f"""
        MATCH (a:Neuron)-[e1:ConnectsTo]->(m:Neuron)-[e2:ConnectsTo]->(d:Neuron)
        WHERE a.bodyId IN {aff_ids}
          AND e1.weight >= {int(cfg.min_synapse_weight)}
          AND e2.weight >= {int(cfg.min_synapse_weight)}
          AND d.status = 'Traced'
          AND d.superclass = 'descending_neuron'
          AND {_side_filter_clause(cfg.hemisphere, 'd')}
        WITH d, sum(e2.weight) AS vis_drive
        ORDER BY vis_drive DESC
        LIMIT {int(cfg.max_descending_efferents)}
        RETURN d.bodyId AS bodyId, d.type AS type, d.superclass AS superclass,
               d.class AS cell_class, d.consensusNt AS consensusNt, d.predictedNt AS predictedNt,
               d.pre AS pre, d.post AS post, d.roiInfo AS roiInfo
        """
    )
    dn_ids = [int(x) for x in dn_df["bodyId"].tolist()]
    if not dn_ids:
        raise RuntimeError(f"No descending_neuron efferents reached from visual afferents in {cfg.dataset}")

    # 3. VNC motor neurons directly driven by our selected descending neurons
    vnc_df = cli.fetch_custom(
        f"""
        MATCH (d:Neuron)-[e:ConnectsTo]->(m:Neuron)
        WHERE d.bodyId IN {dn_ids}
          AND e.weight >= {int(cfg.min_synapse_weight)}
          AND m.status = 'Traced'
          AND m.superclass = 'vnc_motor'
        WITH m, sum(e.weight) AS dn_drive
        ORDER BY dn_drive DESC
        LIMIT {int(cfg.max_vnc_motor_efferents)}
        RETURN m.bodyId AS bodyId, m.type AS type, m.superclass AS superclass,
               m.class AS cell_class, m.consensusNt AS consensusNt, m.predictedNt AS predictedNt,
               m.pre AS pre, m.post AS post, m.roiInfo AS roiInfo
        """
    )
    vnc_ids = [int(x) for x in vnc_df["bodyId"].tolist()]
    eff_ids = list(dict.fromkeys(dn_ids + vnc_ids))

    # 4. Visuomotor bridge interneurons lying directly on visual_projection -> descending_neuron paths
    bridge_df = cli.fetch_custom(
        f"""
        MATCH (a:Neuron)-[e1:ConnectsTo]->(m:Neuron)-[e2:ConnectsTo]->(d:Neuron)
        WHERE a.bodyId IN {aff_ids}
          AND d.bodyId IN {dn_ids}
          AND e1.weight >= {int(cfg.min_synapse_weight)}
          AND e2.weight >= {int(cfg.min_synapse_weight)}
          AND m.status = 'Traced'
          AND m.superclass = 'cb_intrinsic'
          AND NOT m.bodyId IN {aff_ids}
          AND NOT m.bodyId IN {eff_ids}
        WITH m, sum(e1.weight) + sum(e2.weight) AS path_strength
        ORDER BY path_strength DESC
        LIMIT {int(cfg.max_bridge_intrinsic)}
        RETURN m.bodyId AS bodyId, m.type AS type, m.superclass AS superclass,
               m.class AS cell_class, m.consensusNt AS consensusNt, m.predictedNt AS predictedNt,
               m.pre AS pre, m.post AS post, m.roiInfo AS roiInfo
        """
    )

    # 5. Mushroom Body associative plasticity circuit (MBONs + DANs + Kenyon Cells)
    mb_df = cli.fetch_custom(
        f"""
        MATCH (n:Neuron)
        WHERE n.status = 'Traced'
          AND n.class IN ['MBON', 'DAN', 'Kenyon_Cell']
          AND {side_clause}
          AND n.pre > 10 AND n.post > 10
        WITH n,
             CASE n.class WHEN 'MBON' THEN 0 WHEN 'DAN' THEN 1 ELSE 2 END AS prio
        ORDER BY prio ASC, (n.pre + n.post) DESC
        LIMIT {int(cfg.max_mb_intrinsic)}
        RETURN n.bodyId AS bodyId, n.type AS type, n.superclass AS superclass,
               n.class AS cell_class, n.consensusNt AS consensusNt, n.predictedNt AS predictedNt,
               n.pre AS pre, n.post AS post, n.roiInfo AS roiInfo
        """
    )

    # 6. Central Complex navigation neurons (EB / FB / PB / NO)
    cx_df = cli.fetch_custom(
        f"""
        MATCH (n:Neuron)
        WHERE n.status = 'Traced'
          AND n.class = 'CX'
          AND {side_clause}
          AND n.pre > 20 AND n.post > 20
        RETURN n.bodyId AS bodyId, n.type AS type, n.superclass AS superclass,
               n.class AS cell_class, n.consensusNt AS consensusNt, n.predictedNt AS predictedNt,
               n.pre AS pre, n.post AS post, n.roiInfo AS roiInfo
        ORDER BY (n.pre + n.post) DESC
        LIMIT {int(cfg.max_cx_intrinsic)}
        """
    )

    # Merge unique nodes with deterministic role precedence: afferent > efferent > intrinsic
    node_records: dict[int, dict[str, Any]] = {}
    role_batches: list[tuple[str, pd.DataFrame]] = [
        (ROLE_AFFERENT, aff_df),
        (ROLE_EFFERENT, dn_df),
        (ROLE_EFFERENT, vnc_df),
        (ROLE_INTRINSIC, bridge_df),
        (ROLE_INTRINSIC, mb_df),
        (ROLE_INTRINSIC, cx_df),
    ]
    for role, df in role_batches:
        for _, row in df.iterrows():
            bid = int(row["bodyId"])
            if bid in node_records:
                continue
            cell_class = str(row.get("cell_class") or "")
            roi_info = _parse_roi_info(row.get("roiInfo"))
            primary_roi = _select_primary_roi(roi_info, primary_rois, role, cell_class)
            nt_val = row.get("consensusNt") or row.get("predictedNt") or "unknown"
            node_records[bid] = {
                "bodyId": bid,
                "type": str(row.get("type") or row.get("superclass") or "unknown"),
                "superclass": str(row.get("superclass") or ""),
                "cell_class": cell_class,
                "role": role,
                "primary_roi": primary_roi,
                "nt": str(nt_val),
                "pre": float(row.get("pre") or 0.0),
                "post": float(row.get("post") or 0.0),
            }

    ordered_ids = list(node_records.keys())
    id_to_idx = {bid: i for i, bid in enumerate(ordered_ids)}

    # 7. Fetch all verified biological directed synapses within this subgraph
    edges_df = cli.fetch_custom(
        f"""
        MATCH (pre:Neuron)-[c:ConnectsTo]->(post:Neuron)
        WHERE pre.bodyId IN {ordered_ids}
          AND post.bodyId IN {ordered_ids}
          AND c.weight >= {int(cfg.min_synapse_weight)}
        RETURN pre.bodyId AS pre_id, post.bodyId AS post_id, c.weight AS weight
        """
    )

    src_list: list[int] = []
    dst_list: list[int] = []
    w_list: list[float] = []
    plastic_list: list[bool] = []

    for _, row in edges_df.iterrows():
        pre_id = int(row["pre_id"])
        post_id = int(row["post_id"])
        if pre_id == post_id:
            continue
        u = id_to_idx[pre_id]
        v = id_to_idx[post_id]
        src_list.append(u)
        dst_list.append(v)
        w_list.append(float(row["weight"]))

        pre_rec = node_records[pre_id]
        post_rec = node_records[post_id]
        is_plastic = (
            pre_rec["cell_class"] in PLASTIC_CLASSES
            or post_rec["cell_class"] in PLASTIC_CLASSES
            or pre_rec["primary_roi"].startswith(MB_PRIMARY_ROI_PREFIXES)
            or post_rec["primary_roi"].startswith(MB_PRIMARY_ROI_PREFIXES)
        )
        plastic_list.append(is_plastic)

    edge_index = (
        np.array([src_list, dst_list], dtype=np.int64)
        if src_list
        else np.zeros((2, 0), dtype=np.int64)
    )
    edge_weight = np.array(w_list, dtype=np.float32)
    edge_plastic_mask = np.array(plastic_list, dtype=bool)

    node_roles = [node_records[bid]["role"] for bid in ordered_ids]
    node_primary_roi = [node_records[bid]["primary_roi"] for bid in ordered_ids]

    # Pick top represented ROIs for clean visualization while retaining all valid primary ROIs
    roi_counts: dict[str, int] = {}
    for roi in node_primary_roi:
        if roi and roi != "UNKNOWN":
            roi_counts[roi] = roi_counts.get(roi, 0) + 1
    roi_names = sorted(roi_counts.keys())
    top_viz_rois = [
        roi for roi, _ in sorted(roi_counts.items(), key=lambda kv: kv[1], reverse=True)[: cfg.max_visualization_rois]
    ]

    aff_indices = [i for i, r in enumerate(node_roles) if r == ROLE_AFFERENT]
    eff_indices = [i for i, r in enumerate(node_roles) if r == ROLE_EFFERENT]
    reachability = _shortest_hop_reachability(len(ordered_ids), edge_index, aff_indices, eff_indices)

    graph = ConnectomeGraph(
        dataset=cfg.dataset,
        body_ids=ordered_ids,
        node_types=[node_records[bid]["type"] for bid in ordered_ids],
        node_roles=node_roles,
        node_primary_roi=node_primary_roi,
        node_nt=[node_records[bid]["nt"] for bid in ordered_ids],
        node_pre=np.array([node_records[bid]["pre"] for bid in ordered_ids], dtype=np.float32),
        node_post=np.array([node_records[bid]["post"] for bid in ordered_ids], dtype=np.float32),
        edge_index=edge_index,
        edge_weight=edge_weight,
        edge_plastic_mask=edge_plastic_mask,
        roi_names=roi_names,
        metadata={
            "server": cfg.server,
            "dataset": cfg.dataset,
            "hemisphere": cfg.hemisphere,
            "min_synapse_weight": cfg.min_synapse_weight,
            "exported_at_utc": datetime.now(timezone.utc).isoformat(),
            "roi_node_counts": roi_counts,
            "top_viz_rois": top_viz_rois,
            "plastic_edge_count": int(edge_plastic_mask.sum()),
            "reachability": reachability,
        },
    )
    graph.save(cfg.graph_cache_path)
    return graph


def fetch_and_cache_roi_meshes(
    roi_names: list[str],
    config: MCNSExportConfig | None = None,
    *,
    client: Client | None = None,
    force_refresh: bool = False,
) -> dict[str, pv.PolyData]:
    """Fetch 3D ROI meshes from Janelia neuPrint via NAVis and cache locally as `.vtp`."""
    cfg = config or MCNSExportConfig()
    cached = {} if force_refresh else load_roi_meshes(cfg.mesh_cache_dir, roi_names=roi_names)
    missing = [r for r in roi_names if r not in cached]
    if not missing:
        return cached

    cli = client or create_neuprint_client(server=cfg.server, dataset=cfg.dataset)
    fetched: dict[str, pv.PolyData] = {}
    for roi in missing:
        try:
            vol = neu.fetch_roi(roi, client=cli)
            poly = navis_or_trimesh_to_pyvista(vol)
            fetched[roi] = poly
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] Could not fetch ROI mesh '{roi}' from {cfg.dataset}: {exc}")

    if fetched:
        save_roi_meshes(fetched, cfg.mesh_cache_dir)
    return {**cached, **fetched}
