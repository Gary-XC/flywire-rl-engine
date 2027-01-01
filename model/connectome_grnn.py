"""Connectome-constrained Graph Recurrent Neural Network (GRNN) Actor-Critic policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
from torch.distributions import Categorical
from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing


PlasticityMode = Literal["selective", "all_synapses", "frozen"]


@dataclass(frozen=True)
class ConnectomeGRNNConfig:
    """Hyperparameters for the biologically constrained Graph RNN policy."""

    hidden_dim: int = 32
    num_propagation_steps: int = 3
    plasticity_mode: PlasticityMode = "selective"
    plastic_delta_scale: float = 0.25


class ConnectomeSynapseConv(MessagePassing):
    """Directed PyG MessagePassing layer strictly constrained to biological synapses."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__(aggr="add", flow="source_to_target")
        self.msg_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Propagate neural activity across biological edges.

        Args:
            h: Node states of shape `[B, N, H]`.
            edge_index: Biological directed synapses `[2, E]`.
            edge_weight: Effective scalar synaptic weights `[E]`.

        Returns:
            Aggregated postsynaptic currents of shape `[B, N, H]`.
        """
        batch_size, num_nodes, hidden_dim = h.shape
        projected = self.msg_proj(h)  # [B, N, H]
        # Pack batch into feature dimension so PyG runs a single shared-topology pass
        packed = projected.permute(1, 0, 2).reshape(num_nodes, batch_size * hidden_dim)
        out = self.propagate(
            edge_index,
            x=packed,
            edge_weight=edge_weight,
            size=(num_nodes, num_nodes),
        )
        return out.reshape(num_nodes, batch_size, hidden_dim).permute(1, 0, 2).contiguous()

    def message(self, x_j: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        return edge_weight.unsqueeze(-1) * x_j


class ConnectomeGRNNPolicy(nn.Module):
    """Recurrent Graph Neural Network Actor-Critic constrained by a biological connectome.

    Signal flow per environment step:
      1. Visual frame spatial contrast & temporal motion delta (`I_t - I_{t-1}`) are
         injected strictly into Optic Lobe `afferent_idx` nodes (lamina-style coding).
      2. Optional dopaminergic reward modulation pulses Mushroom Body plastic neurons.
      3. Signals propagate for `num_propagation_steps` ticks through `ConnectomeSynapseConv`
         (strictly along verified biological `edge_index`) wrapped in a shared `GRUCell`.
      4. Actor logits and Critic value are read out strictly from `efferent_idx` motor/descending
         neuron hidden states.
    """

    def __init__(
        self,
        graph_data: Data,
        num_actions: int,
        config: ConnectomeGRNNConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or ConnectomeGRNNConfig()
        self.num_actions = int(num_actions)
        self.num_nodes = int(graph_data.num_nodes)
        self.num_edges = int(graph_data.edge_index.shape[1])
        self.hidden_dim = int(self.config.hidden_dim)
        self.roi_names: list[str] = list(getattr(graph_data, "roi_names", []))

        # Structural connectome buffers (fixed topology & baseline weights)
        self.register_buffer("edge_index", graph_data.edge_index.long())
        self.register_buffer("base_edge_weight", graph_data.edge_weight.float())
        self.register_buffer("edge_plastic_mask", graph_data.edge_plastic_mask.bool())
        self.register_buffer("node_features", graph_data.x.float())
        self.register_buffer("afferent_idx", graph_data.afferent_idx.long())
        self.register_buffer("intrinsic_idx", graph_data.intrinsic_idx.long())
        self.register_buffer("efferent_idx", graph_data.efferent_idx.long())
        self.register_buffer("node_roi_idx", graph_data.node_roi_idx.long())

        # Identify Mushroom Body / plastic nodes receiving dopaminergic reward signals
        plastic_node_mask = torch.zeros(self.num_nodes, dtype=torch.bool)
        if self.num_edges > 0 and bool(self.edge_plastic_mask.any().item()):
            plastic_edges = self.edge_index[:, self.edge_plastic_mask]
            plastic_node_mask[plastic_edges[0]] = True
            plastic_node_mask[plastic_edges[1]] = True
        self.register_buffer("plastic_node_idx", torch.nonzero(plastic_node_mask, as_tuple=False).flatten())

        # Precompute binary ROI aggregation matrix [num_rois, N] for fast visualizer readout
        num_rois = len(self.roi_names)
        roi_avg = torch.zeros((num_rois, self.num_nodes), dtype=torch.float32)
        for roi_i in range(num_rois):
            mask = self.node_roi_idx == roi_i
            count = int(mask.sum().item())
            if count > 0:
                roi_avg[roi_i, mask] = 1.0 / count
        self.register_buffer("roi_avg_matrix", roi_avg)

        # Plastic synaptic delta parameter (masked according to plasticity_mode)
        if self.config.plasticity_mode == "selective":
            plastic_mask_f = self.edge_plastic_mask.float()
            requires_grad = bool(self.edge_plastic_mask.any().item())
        elif self.config.plasticity_mode == "all_synapses":
            plastic_mask_f = torch.ones(self.num_edges, dtype=torch.float32)
            requires_grad = self.num_edges > 0
        elif self.config.plasticity_mode == "frozen":
            plastic_mask_f = torch.zeros(self.num_edges, dtype=torch.float32)
            requires_grad = False
        else:
            raise ValueError(f"Unsupported plasticity_mode: {self.config.plasticity_mode}")

        self.register_buffer("active_plastic_mask", plastic_mask_f)
        self.plastic_edge_delta = nn.Parameter(
            torch.zeros(self.num_edges, dtype=torch.float32),
            requires_grad=requires_grad,
        )

        # Lamina-style sensory encoding: [spatial_contrast, temporal_motion_delta] -> H
        self.afferent_encoder = nn.Linear(2, self.hidden_dim)
        # Dopaminergic neuromodulation projection into Mushroom Body plastic circuit
        self.dopamine_encoder = nn.Linear(1, self.hidden_dim)
        # Gentle static biological node-identity bias
        self.node_feature_encoder = nn.Linear(graph_data.x.shape[1], self.hidden_dim)

        # Connectome message passing + recurrent neuronal membrane/state dynamics
        self.synapse_conv = ConnectomeSynapseConv(self.hidden_dim)
        self.synapse_norm = nn.LayerNorm(self.hidden_dim)
        self.gru_cell = nn.GRUCell(self.hidden_dim, self.hidden_dim)

        # Efferent motor neuron firing-rate readout -> Actor / Critic heads
        num_efferents = int(self.efferent_idx.numel())
        self.efferent_firing_head = nn.Sequential(
            nn.Linear(self.hidden_dim, 1),
            nn.Tanh(),
        )
        self.actor_head = nn.Linear(num_efferents, self.num_actions)
        self.critic_head = nn.Linear(num_efferents, 1)

        # Most recent per-node temporal transient ||h_t - h_{t-1}|| for calcium-imaging viz
        self.last_node_transient: torch.Tensor | None = None

    @property
    def num_afferents(self) -> int:
        return int(self.afferent_idx.numel())

    @property
    def num_efferents(self) -> int:
        return int(self.efferent_idx.numel())

    def initial_state(self, batch_size: int = 1, device: torch.device | None = None) -> torch.Tensor:
        """Create a zero-initialized recurrent hidden state `[B, N, H]`."""
        dev = device or self.base_edge_weight.device
        return torch.zeros((batch_size, self.num_nodes, self.hidden_dim), device=dev, dtype=torch.float32)

    def effective_edge_weights(self) -> torch.Tensor:
        """Return baseline biological weights plus bounded selectively plastic deltas."""
        delta = torch.tanh(self.plastic_edge_delta) * self.config.plastic_delta_scale
        return self.base_edge_weight + delta * self.active_plastic_mask

    def forward_step(
        self,
        afferent_obs: torch.Tensor,
        h_prev: torch.Tensor | None = None,
        *,
        prev_obs: torch.Tensor | None = None,
        dopamine_signal: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one environment timestep through the connectome Graph RNN.

        Args:
            afferent_obs: Encoded visual input `[B, num_afferents]` (or `[num_afferents]`).
            h_prev: Previous recurrent state `[B, N, H]` (or `None` to zero-init).
            prev_obs: Optional previous visual input for motion-contrast coding (`I_t - I_{t-1}`).
            dopamine_signal: Optional scalar reward proxy `[B]` or `[B, 1]` injected into
                Mushroom Body plastic neurons.

        Returns:
            logits: Action logits `[B, num_actions]`.
            value: State value estimate `[B]`.
            h_next: Updated recurrent state `[B, N, H]`.
            node_activity: Per-node firing magnitude `[B, N]` (detached for visualization).
        """
        if afferent_obs.ndim == 1:
            afferent_obs = afferent_obs.unsqueeze(0)

        batch_size = afferent_obs.shape[0]
        if afferent_obs.shape[1] != self.num_afferents:
            raise ValueError(
                f"Expected afferent_obs dim {self.num_afferents}, got {afferent_obs.shape[1]}"
            )

        h_start = (
            self.initial_state(batch_size, device=afferent_obs.device)
            if h_prev is None
            else h_prev
        )
        h = h_start

        # Lamina-style visual contrast coding: spatial contrast + temporal motion delta
        obs_mean = afferent_obs.mean(dim=-1, keepdim=True)
        obs_std = afferent_obs.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-3)
        spatial_contrast = ((afferent_obs - obs_mean) / obs_std).clamp(-3.0, 3.0)

        if prev_obs is not None:
            if prev_obs.ndim == 1:
                prev_obs = prev_obs.unsqueeze(0)
            temporal_delta = ((afferent_obs - prev_obs) * 6.0).clamp(-3.0, 3.0)
        else:
            temporal_delta = torch.zeros_like(spatial_contrast)

        visual_channels = torch.stack([spatial_contrast, temporal_delta], dim=-1)  # [B, N_aff, 2]

        # Gentle biological cell-property bias [1, N, H] (kept small so visual waves dominate)
        node_bias = 0.15 * self.node_feature_encoder(self.node_features).unsqueeze(0)

        # Sensory injection strictly at Optic Lobe afferent node indices
        afferent_drive = 1.8 * self.afferent_encoder(visual_channels)  # [B, N_aff, H]
        sensory_tensor = torch.zeros(
            (batch_size, self.num_nodes, self.hidden_dim),
            device=afferent_obs.device,
            dtype=afferent_obs.dtype,
        )
        sensory_tensor[:, self.afferent_idx, :] = afferent_drive

        # Optional dopaminergic reward modulation into Mushroom Body plastic neurons
        if dopamine_signal is not None and self.plastic_node_idx.numel() > 0:
            da = dopamine_signal.reshape(batch_size, 1).to(
                device=afferent_obs.device, dtype=afferent_obs.dtype
            )
            da_drive = torch.tanh(da * 0.25)
            da_vec = 1.2 * self.dopamine_encoder(da_drive).unsqueeze(1)  # [B, 1, H]
            sensory_tensor[:, self.plastic_node_idx, :] = (
                sensory_tensor[:, self.plastic_node_idx, :] + da_vec
            )

        eff_weights = self.effective_edge_weights()
        ticks = max(1, int(self.config.num_propagation_steps))
        for tick in range(ticks):
            synaptic_raw = self.synapse_conv(h, self.edge_index, eff_weights)
            synaptic_input = self.synapse_norm(synaptic_raw)
            drive_gain = 1.0 if tick == 0 else 0.35
            cell_input = synaptic_input + drive_gain * sensory_tensor + node_bias
            h = self.gru_cell(
                cell_input.reshape(batch_size * self.num_nodes, self.hidden_dim),
                h.reshape(batch_size * self.num_nodes, self.hidden_dim),
            ).reshape(batch_size, self.num_nodes, self.hidden_dim)

        # Motor readout strictly from descending / VNC efferent nodes
        efferent_states = h[:, self.efferent_idx, :]  # [B, N_eff, H]
        motor_rates = self.efferent_firing_head(efferent_states).squeeze(-1)  # [B, N_eff]
        logits = self.actor_head(motor_rates)
        value = self.critic_head(motor_rates).squeeze(-1)

        node_activity = h.detach().norm(dim=-1) / (self.hidden_dim**0.5)
        self.last_node_transient = (h - h_start).detach().norm(dim=-1) / (self.hidden_dim**0.5)
        return logits, value, h, node_activity

    @torch.no_grad()
    def act(
        self,
        afferent_obs: torch.Tensor,
        h_prev: torch.Tensor | None = None,
        *,
        prev_obs: torch.Tensor | None = None,
        dopamine_signal: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Sample (or argmax) an action for rollout collection."""
        logits, value, h_next, node_activity = self.forward_step(
            afferent_obs,
            h_prev,
            prev_obs=prev_obs,
            dopamine_signal=dopamine_signal,
        )
        dist = Categorical(logits=logits)
        action = logits.argmax(dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        return {
            "action": action,
            "log_prob": log_prob,
            "value": value,
            "h_next": h_next,
            "node_activity": node_activity,
            "node_transient": self.last_node_transient,
        }

    def aggregate_roi_activations(self, node_activity: torch.Tensor) -> dict[str, float]:
        """Aggregate `[N]` or `[B, N]` node activation tensor into `{roi_name: score}`."""
        if node_activity.ndim == 2:
            node_vec = node_activity.mean(dim=0)
        elif node_activity.ndim == 1:
            node_vec = node_activity
        else:
            raise ValueError(f"Expected 1D or 2D node_activity, got shape {node_activity.shape}")

        if not self.roi_names:
            return {}

        roi_scores = (self.roi_avg_matrix @ node_vec.to(self.roi_avg_matrix.device)).detach().cpu()
        return {
            name: float(roi_scores[i].item())
            for i, name in enumerate(self.roi_names)
        }
