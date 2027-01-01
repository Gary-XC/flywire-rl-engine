"""Connectome graph container and PyTorch Geometric Data conversion utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Data


ROLE_AFFERENT = "afferent"
ROLE_INTRINSIC = "intrinsic"
ROLE_EFFERENT = "efferent"
VALID_ROLES = (ROLE_AFFERENT, ROLE_INTRINSIC, ROLE_EFFERENT)

NT_SIGN_MAP: dict[str, float] = {
    "acetylcholine": 1.0,
    "ach": 1.0,
    "gaba": -1.0,
    "glutamate": -1.0,
    "glut": -1.0,
    "dopamine": 0.5,
    "serotonin": 0.5,
    "octopamine": 0.5,
    "tyramine": 0.5,
    "histamine": -1.0,
}


def neurotransmitter_sign(nt: str | None) -> float:
    """Map Drosophila neurotransmitter labels to signed physiological polarity."""
    if not nt:
        return 0.0
    key = str(nt).strip().lower()
    return NT_SIGN_MAP.get(key, 0.0)


@dataclass
class ConnectomeGraph:
    """Biologically grounded connectome subgraph with ROI and role annotations."""

    dataset: str
    body_ids: list[int]
    node_types: list[str]
    node_roles: list[str]
    node_primary_roi: list[str]
    node_nt: list[str]
    node_pre: np.ndarray
    node_post: np.ndarray
    edge_index: np.ndarray  # shape [2, E], int64
    edge_weight: np.ndarray  # shape [E], float32 (raw positive synapse counts)
    edge_plastic_mask: np.ndarray  # shape [E], bool
    roi_names: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.body_ids)
        if n == 0:
            raise ValueError("ConnectomeGraph cannot be empty")
        if not (
            len(self.node_types)
            == len(self.node_roles)
            == len(self.node_primary_roi)
            == len(self.node_nt)
            == n
        ):
            raise ValueError("Node metadata lists must all have length N")

        invalid_roles = set(self.node_roles) - set(VALID_ROLES)
        if invalid_roles:
            raise ValueError(f"Invalid node roles: {invalid_roles}")

        self.node_pre = np.asarray(self.node_pre, dtype=np.float32).reshape(n)
        self.node_post = np.asarray(self.node_post, dtype=np.float32).reshape(n)
        self.edge_index = np.asarray(self.edge_index, dtype=np.int64)
        if self.edge_index.ndim != 2 or self.edge_index.shape[0] != 2:
            raise ValueError(f"edge_index must have shape [2, E], got {self.edge_index.shape}")

        e = self.edge_index.shape[1]
        self.edge_weight = np.asarray(self.edge_weight, dtype=np.float32).reshape(e)
        self.edge_plastic_mask = np.asarray(self.edge_plastic_mask, dtype=bool).reshape(e)

        if e > 0:
            if int(self.edge_index.min()) < 0 or int(self.edge_index.max()) >= n:
                raise ValueError("edge_index contains out-of-range node indices")

        if not self.roi_names:
            self.roi_names = sorted({r for r in self.node_primary_roi if r and r != "UNKNOWN"})

    @property
    def num_nodes(self) -> int:
        return len(self.body_ids)

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])

    def role_counts(self) -> dict[str, int]:
        return {role: sum(1 for r in self.node_roles if r == role) for role in VALID_ROLES}

    def to_pyg_data(
        self,
        *,
        use_nt_sign: bool = True,
        log_scale_weights: bool = True,
        normalize_in_degree: bool = True,
    ) -> Data:
        """Convert this biological connectome subgraph into a PyG `Data` object."""
        n = self.num_nodes
        e = self.num_edges

        # Build static biological node features: [is_aff, is_int, is_eff, log_pre, log_post, nt_sign]
        x = np.zeros((n, 6), dtype=np.float32)
        for i, role in enumerate(self.node_roles):
            if role == ROLE_AFFERENT:
                x[i, 0] = 1.0
            elif role == ROLE_INTRINSIC:
                x[i, 1] = 1.0
            elif role == ROLE_EFFERENT:
                x[i, 2] = 1.0

        log_pre = np.log1p(np.maximum(self.node_pre, 0.0))
        log_post = np.log1p(np.maximum(self.node_post, 0.0))
        x[:, 3] = log_pre / max(float(log_pre.max()), 1.0)
        x[:, 4] = log_post / max(float(log_post.max()), 1.0)
        nt_signs = np.array([neurotransmitter_sign(nt) for nt in self.node_nt], dtype=np.float32)
        x[:, 5] = nt_signs

        # Synaptic weight normalization (preserves biological sign & relative strength)
        raw_w = np.maximum(self.edge_weight.astype(np.float32), 0.0)
        scaled_w = np.log1p(raw_w) if log_scale_weights else raw_w.copy()

        if normalize_in_degree and e > 0:
            dst = self.edge_index[1]
            in_sum = np.zeros(n, dtype=np.float32)
            np.add.at(in_sum, dst, scaled_w)
            denom = np.maximum(in_sum[dst], 1.0)
            scaled_w = scaled_w / denom
        elif e > 0:
            max_w = float(scaled_w.max())
            if max_w > 0:
                scaled_w = scaled_w / max_w

        if use_nt_sign and e > 0:
            src_signs = nt_signs[self.edge_index[0]]
            # Default unknown/unannotated polarity to excitatory (+1) so pathways stay active
            edge_signs = np.where(src_signs == 0.0, 1.0, np.sign(src_signs)).astype(np.float32)
            signed_w = scaled_w * edge_signs
        else:
            edge_signs = np.ones(e, dtype=np.float32)
            signed_w = scaled_w

        roi_to_idx = {name: idx for idx, name in enumerate(self.roi_names)}
        node_roi_idx = np.array(
            [roi_to_idx.get(roi, -1) for roi in self.node_primary_roi],
            dtype=np.int64,
        )

        afferent_idx = np.array(
            [i for i, r in enumerate(self.node_roles) if r == ROLE_AFFERENT], dtype=np.int64
        )
        intrinsic_idx = np.array(
            [i for i, r in enumerate(self.node_roles) if r == ROLE_INTRINSIC], dtype=np.int64
        )
        efferent_idx = np.array(
            [i for i, r in enumerate(self.node_roles) if r == ROLE_EFFERENT], dtype=np.int64
        )

        if len(afferent_idx) == 0 or len(efferent_idx) == 0:
            raise ValueError(
                f"ConnectomeGraph requires >=1 afferent and >=1 efferent node; got counts {self.role_counts()}"
            )

        data = Data(
            x=torch.from_numpy(x),
            edge_index=torch.from_numpy(self.edge_index.copy()),
            edge_weight=torch.from_numpy(signed_w.astype(np.float32)),
            edge_weight_raw=torch.from_numpy(raw_w.astype(np.float32)),
            edge_sign=torch.from_numpy(edge_signs.astype(np.float32)),
            edge_plastic_mask=torch.from_numpy(self.edge_plastic_mask.copy()),
            afferent_idx=torch.from_numpy(afferent_idx),
            intrinsic_idx=torch.from_numpy(intrinsic_idx),
            efferent_idx=torch.from_numpy(efferent_idx),
            node_roi_idx=torch.from_numpy(node_roi_idx),
            num_nodes=n,
        )
        data.roi_names = list(self.roi_names)
        data.dataset = self.dataset
        data.body_ids = list(self.body_ids)
        data.node_types = list(self.node_types)
        return data

    def save(self, path: str | Path) -> Path:
        """Persist the connectome graph to disk as a safe plain-dict `.pt` archive."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": self.dataset,
            "body_ids": [int(b) for b in self.body_ids],
            "node_types": list(self.node_types),
            "node_roles": list(self.node_roles),
            "node_primary_roi": list(self.node_primary_roi),
            "node_nt": list(self.node_nt),
            "node_pre": torch.from_numpy(self.node_pre),
            "node_post": torch.from_numpy(self.node_post),
            "edge_index": torch.from_numpy(self.edge_index),
            "edge_weight": torch.from_numpy(self.edge_weight),
            "edge_plastic_mask": torch.from_numpy(self.edge_plastic_mask),
            "roi_names": list(self.roi_names),
            "metadata": self.metadata,
        }
        torch.save(payload, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "ConnectomeGraph":
        """Load a previously saved `ConnectomeGraph` from disk."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        return cls(
            dataset=str(payload["dataset"]),
            body_ids=list(payload["body_ids"]),
            node_types=list(payload["node_types"]),
            node_roles=list(payload["node_roles"]),
            node_primary_roi=list(payload["node_primary_roi"]),
            node_nt=list(payload["node_nt"]),
            node_pre=payload["node_pre"].numpy(),
            node_post=payload["node_post"].numpy(),
            edge_index=payload["edge_index"].numpy(),
            edge_weight=payload["edge_weight"].numpy(),
            edge_plastic_mask=payload["edge_plastic_mask"].numpy(),
            roi_names=list(payload["roi_names"]),
            metadata=dict(payload.get("metadata", {})),
        )
