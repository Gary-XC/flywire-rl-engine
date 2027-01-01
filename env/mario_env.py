"""Gymnasium wrapper for Super Mario Bros mapped to connectome afferent inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import gym_super_mario_bros
import numpy as np
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace

from env.sensory_encoder import OmmatidiaSensoryEncoder, SensoryEncoderConfig


@dataclass(frozen=True)
class MarioEnvConfig:
    """Configuration for the Super Mario Bros connectome environment."""

    env_id: str = "SuperMarioBros-v0"
    frame_skip: int = 4
    sensory: SensoryEncoderConfig = SensoryEncoderConfig()


class MarioConnectomeEnv(gym.Wrapper):
    """Wraps `gym-super-mario-bros` with `SIMPLE_MOVEMENT` and photoreceptor encoding.

    Observations returned from `reset()` and `step()` are 1D float32 arrays of shape
    `(num_afferents,)` ready to inject directly into the Optic Lobe afferent nodes
    of the connectome Graph RNN. The latest raw RGB frame is stored on
    `self.last_rgb_frame` for diagnostics or live video display.
    """

    def __init__(
        self,
        num_afferents: int,
        config: MarioEnvConfig | None = None,
        actions: list[list[str]] | None = None,
    ) -> None:
        self.config = config or MarioEnvConfig()
        self.actions = actions or SIMPLE_MOVEMENT
        base_env = gym_super_mario_bros.make(self.config.env_id)
        joypad_env = JoypadSpace(base_env, self.actions)
        super().__init__(joypad_env)

        self.encoder = OmmatidiaSensoryEncoder(
            num_afferents=num_afferents,
            config=self.config.sensory,
        )
        self.last_rgb_frame: np.ndarray | None = None

        low = -1.0 if self.config.sensory.normalize_zero_mean else 0.0
        self.observation_space = gym.spaces.Box(
            low=low,
            high=1.0,
            shape=(num_afferents,),
            dtype=np.float32,
        )

    @property
    def num_actions(self) -> int:
        return int(self.action_space.n)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        self.last_rgb_frame = np.asarray(obs, dtype=np.uint8)
        encoded = self.encoder.encode(self.last_rgb_frame)
        return encoded, dict(info)

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        total_reward = 0.0
        terminated = False
        truncated = False
        info: dict[str, Any] = {}
        obs: np.ndarray | None = None

        repeats = max(1, int(self.config.frame_skip))
        for _ in range(repeats):
            obs, reward, terminated, truncated, info = self.env.step(int(action))
            total_reward += float(reward)
            if terminated or truncated:
                break

        assert obs is not None
        self.last_rgb_frame = np.asarray(obs, dtype=np.uint8)
        encoded = self.encoder.encode(self.last_rgb_frame)
        return encoded, total_reward, terminated, truncated, dict(info)
