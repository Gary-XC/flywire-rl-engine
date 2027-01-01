"""Minimal recurrent PPO rollout collector and policy optimization update."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from model.connectome_grnn import ConnectomeGRNNPolicy


@dataclass(frozen=True)
class PPOConfig:
    """Hyperparameters for recurrent PPO updates on the Connectome GRNN."""

    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    ppo_epochs: int = 2
    normalize_advantages: bool = True


@dataclass
class RolloutBatch:
    """On-policy trajectory segment collected from a single environment."""

    observations: torch.Tensor  # [T, num_afferents]
    actions: torch.Tensor  # [T]
    old_log_probs: torch.Tensor  # [T]
    rewards: torch.Tensor  # [T]
    dones: torch.Tensor  # [T] float (1.0 when episode ended on step t)
    values: torch.Tensor  # [T]
    initial_h: torch.Tensor  # [1, N, H]
    last_value: float
    last_done: bool
    node_activities: torch.Tensor  # [T, N]
    roi_activations_per_step: list[dict[str, float]] = field(default_factory=list)
    mean_roi_activations: dict[str, float] = field(default_factory=dict)
    infos: list[dict[str, Any]] = field(default_factory=list)


class RecurrentPPOTrainer:
    """Collects rollouts and performs clipped PPO updates on `ConnectomeGRNNPolicy`."""

    def __init__(
        self,
        policy: ConnectomeGRNNPolicy,
        config: PPOConfig | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        self.policy = policy
        self.config = config or PPOConfig()
        self.device = torch.device(device) if device is not None else next(policy.parameters()).device
        self.policy.to(self.device)
        self.optimizer = torch.optim.Adam(
            [p for p in self.policy.parameters() if p.requires_grad],
            lr=self.config.learning_rate,
        )

    def collect_rollout(
        self,
        env: Any,
        num_steps: int,
        *,
        obs: np.ndarray | None = None,
        h_state: torch.Tensor | None = None,
    ) -> tuple[RolloutBatch, np.ndarray, torch.Tensor]:
        """Collect `num_steps` sequential transitions while recording brain activations."""
        if num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {num_steps}")

        self.policy.eval()
        if obs is None:
            obs, _ = env.reset()
        h = self.policy.initial_state(1, device=self.device) if h_state is None else h_state.to(self.device)
        initial_h = h.detach().clone()

        obs_list: list[np.ndarray] = []
        act_list: list[int] = []
        logp_list: list[float] = []
        rew_list: list[float] = []
        done_list: list[float] = []
        val_list: list[float] = []
        node_act_list: list[torch.Tensor] = []
        roi_hist: list[dict[str, float]] = []
        infos: list[dict[str, Any]] = []

        last_done = False
        prev_obs_t: torch.Tensor | None = None
        prev_reward = 0.0
        for _ in range(num_steps):
            obs_arr = np.asarray(obs, dtype=np.float32)
            obs_tensor = torch.from_numpy(obs_arr).unsqueeze(0).to(self.device)
            da_tensor = torch.tensor([[prev_reward]], dtype=torch.float32, device=self.device)
            step_out = self.policy.act(
                obs_tensor,
                h,
                prev_obs=prev_obs_t,
                dopamine_signal=da_tensor,
            )

            action = int(step_out["action"].item())
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)

            obs_list.append(obs_arr)
            act_list.append(action)
            logp_list.append(float(step_out["log_prob"].item()))
            rew_list.append(float(reward))
            done_list.append(1.0 if done else 0.0)
            val_list.append(float(step_out["value"].item()))
            node_act = step_out["node_activity"].squeeze(0).cpu()
            node_act_list.append(node_act)
            roi_hist.append(self.policy.aggregate_roi_activations(node_act))
            infos.append(dict(info))

            h = step_out["h_next"].detach()
            last_done = done
            if done:
                next_obs, _ = env.reset()
                h = self.policy.initial_state(1, device=self.device)
                prev_obs_t = None
                prev_reward = 0.0
            else:
                prev_obs_t = obs_tensor
                prev_reward = float(reward)
            obs = next_obs

        # Bootstrap value for final state
        with torch.no_grad():
            final_obs_t = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0).to(self.device)
            da_final = torch.tensor([[prev_reward]], dtype=torch.float32, device=self.device)
            _, last_val_t, _, _ = self.policy.forward_step(
                final_obs_t,
                h,
                prev_obs=prev_obs_t,
                dopamine_signal=da_final,
            )
            last_value = 0.0 if last_done else float(last_val_t.item())

        node_activities = torch.stack(node_act_list, dim=0)  # [T, N]
        mean_roi = self.policy.aggregate_roi_activations(node_activities)

        batch = RolloutBatch(
            observations=torch.from_numpy(np.stack(obs_list, axis=0)).float(),
            actions=torch.tensor(act_list, dtype=torch.long),
            old_log_probs=torch.tensor(logp_list, dtype=torch.float32),
            rewards=torch.tensor(rew_list, dtype=torch.float32),
            dones=torch.tensor(done_list, dtype=torch.float32),
            values=torch.tensor(val_list, dtype=torch.float32),
            initial_h=initial_h.cpu(),
            last_value=last_value,
            last_done=last_done,
            node_activities=node_activities,
            roi_activations_per_step=roi_hist,
            mean_roi_activations=mean_roi,
            infos=infos,
        )
        return batch, np.asarray(obs, dtype=np.float32), h

    def compute_gae(self, batch: RolloutBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Generalized Advantage Estimates and discounted returns."""
        t_steps = batch.rewards.shape[0]
        advantages = torch.zeros(t_steps, dtype=torch.float32)
        gae = 0.0
        next_value = batch.last_value

        for t in reversed(range(t_steps)):
            non_terminal = 1.0 - float(batch.dones[t].item())
            delta = (
                float(batch.rewards[t].item())
                + self.config.gamma * next_value * non_terminal
                - float(batch.values[t].item())
            )
            gae = delta + self.config.gamma * self.config.gae_lambda * non_terminal * gae
            advantages[t] = gae
            next_value = float(batch.values[t].item())

        returns = advantages + batch.values
        return advantages, returns

    def update(self, batch: RolloutBatch) -> dict[str, float]:
        """Run clipped recurrent PPO epochs over the collected trajectory."""
        self.policy.train()
        advantages, returns = self.compute_gae(batch)
        if self.config.normalize_advantages and advantages.numel() > 1:
            std = advantages.std(unbiased=False)
            if float(std.item()) > 1e-8:
                advantages = (advantages - advantages.mean()) / (std + 1e-8)

        obs_t = batch.observations.to(self.device)
        act_t = batch.actions.to(self.device)
        old_logp_t = batch.old_log_probs.to(self.device)
        adv_t = advantages.to(self.device)
        ret_t = returns.to(self.device)
        dones_t = batch.dones.to(self.device)
        init_h = batch.initial_h.to(self.device)

        metrics: dict[str, float] = {}
        t_steps = obs_t.shape[0]

        for _ in range(self.config.ppo_epochs):
            h = init_h
            prev_obs_t: torch.Tensor | None = None
            prev_rew_val = 0.0
            logits_seq: list[torch.Tensor] = []
            values_seq: list[torch.Tensor] = []

            for t in range(t_steps):
                cur_obs = obs_t[t : t + 1]
                da_t = torch.tensor([[prev_rew_val]], dtype=torch.float32, device=self.device)
                logits, value, h, _ = self.policy.forward_step(
                    cur_obs,
                    h,
                    prev_obs=prev_obs_t,
                    dopamine_signal=da_t,
                )
                logits_seq.append(logits.squeeze(0))
                values_seq.append(value.squeeze(0))
                if float(dones_t[t].item()) > 0.5:
                    h = self.policy.initial_state(1, device=self.device)
                    prev_obs_t = None
                    prev_rew_val = 0.0
                else:
                    prev_obs_t = cur_obs
                    prev_rew_val = float(batch.rewards[t].item())

            all_logits = torch.stack(logits_seq, dim=0)
            all_values = torch.stack(values_seq, dim=0)

            dist = Categorical(logits=all_logits)
            new_logp = dist.log_prob(act_t)
            entropy = dist.entropy().mean()

            log_ratio = new_logp - old_logp_t
            ratio = torch.exp(log_ratio)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(
                ratio, 1.0 - self.config.clip_epsilon, 1.0 + self.config.clip_epsilon
            ) * adv_t
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(all_values, ret_t)
            total_loss = (
                policy_loss
                + self.config.value_coef * value_loss
                - self.config.entropy_coef * entropy
            )

            self.optimizer.zero_grad(set_to_none=True)
            total_loss.backward()

            plastic_grad_norm = 0.0
            non_plastic_grad_norm = 0.0
            if self.policy.plastic_edge_delta.grad is not None:
                p_grad = self.policy.plastic_edge_delta.grad
                mask = self.policy.active_plastic_mask > 0.5
                if mask.any():
                    plastic_grad_norm = float(p_grad[mask].norm().item())
                if (~mask).any():
                    non_plastic_grad_norm = float(p_grad[~mask].norm().item())

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.policy.parameters() if p.requires_grad],
                    self.config.max_grad_norm,
                ).item()
            )
            self.optimizer.step()

            approx_kl = float(((ratio - 1.0) - log_ratio).mean().detach().item())
            metrics = {
                "total_loss": float(total_loss.detach().item()),
                "policy_loss": float(policy_loss.detach().item()),
                "value_loss": float(value_loss.detach().item()),
                "entropy": float(entropy.detach().item()),
                "approx_kl": approx_kl,
                "grad_norm": grad_norm,
                "plastic_grad_norm": plastic_grad_norm,
                "non_plastic_grad_norm": non_plastic_grad_norm,
                "mean_reward": float(batch.rewards.mean().item()),
                "total_reward": float(batch.rewards.sum().item()),
            }

        return metrics
