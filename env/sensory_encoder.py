"""Sensory encoding from Mario RGB frames to Drosophila photoreceptor/afferent inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np


SamplingMode = Literal["grid", "hex"]


@dataclass(frozen=True)
class SensoryEncoderConfig:
    """Configuration for mapping NES RGB frames to afferent neuron activations."""

    grid_height: int = 28
    grid_width: int = 28
    sampling_mode: SamplingMode = "grid"
    normalize_zero_mean: bool = False
    binocular_duplication: bool = False

    @property
    def base_dim(self) -> int:
        return self.grid_height * self.grid_width

    @property
    def raw_output_dim(self) -> int:
        return self.base_dim * (2 if self.binocular_duplication else 1)


class OmmatidiaSensoryEncoder:
    """Downsamples Mario RGB frames into grayscale photoreceptor/ommatidia signals.

    Supports both Cartesian grid sampling (default 28x28 = 784 ommatidia) and
    staggered hexagonal sampling mimicking the Drosophila compound eye lattice,
    then maps deterministically to any target number of afferent neurons in the
    connectome graph.
    """

    def __init__(
        self,
        num_afferents: int,
        config: SensoryEncoderConfig | None = None,
    ) -> None:
        if num_afferents <= 0:
            raise ValueError(f"num_afferents must be positive, got {num_afferents}")
        self.config = config or SensoryEncoderConfig()
        self.num_afferents = int(num_afferents)
        self._hex_coords: tuple[np.ndarray, np.ndarray] | None = None

        # Precompute deterministic retinotopic projection index or pooling map
        # when the biological afferent count differs from raw grid size.
        raw_dim = self.config.raw_output_dim
        self._exact_match = raw_dim == self.num_afferents
        if not self._exact_match:
            self._projection_matrix = self._build_retinotopic_map(raw_dim, self.num_afferents)
        else:
            self._projection_matrix = None

    @staticmethod
    def _build_retinotopic_map(src_dim: int, dst_dim: int) -> np.ndarray:
        """Build a sparse row-normalized retinotopic resampling matrix [dst_dim, src_dim]."""
        # Linear interpolation across ordered visual field indices preserves spatial
        # locality without adding trainable dense CNN weights.
        src_positions = np.linspace(0.0, 1.0, src_dim, dtype=np.float32)
        dst_positions = np.linspace(0.0, 1.0, dst_dim, dtype=np.float32)
        # Gaussian receptive field width tuned to neighbor spacing
        sigma = max(1.0 / max(src_dim, dst_dim), 0.75 / max(min(src_dim, dst_dim), 1))
        diff = dst_positions[:, None] - src_positions[None, :]
        weights = np.exp(-0.5 * (diff / sigma) ** 2).astype(np.float32)
        # Keep top local support and row-normalize
        weights[weights < 1e-3] = 0.0
        row_sums = weights.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        return weights / row_sums

    def _sample_hex(self, gray: np.ndarray) -> np.ndarray:
        """Sample a grayscale image on a staggered hexagonal ommatidial lattice."""
        h_in, w_in = gray.shape
        gh, gw = self.config.grid_height, self.config.grid_width

        if self._hex_coords is None or self._hex_coords[0].shape != (gh, gw):
            ys = np.linspace(0.5, h_in - 0.5, gh, dtype=np.float32)
            xs_base = np.linspace(0.5, w_in - 1.5, gw, dtype=np.float32)
            dx = (w_in - 2.0) / max(gw - 1, 1)
            grid_x = np.tile(xs_base, (gh, 1))
            # Shift odd rows by half an ommatidial pitch
            grid_x[1::2, :] += 0.5 * dx
            grid_x = np.clip(grid_x, 0.0, w_in - 1.0)
            grid_y = np.tile(ys[:, None], (1, gw))
            self._hex_coords = (grid_x.astype(np.float32), grid_y.astype(np.float32))

        map_x, map_y = self._hex_coords
        sampled = cv2.remap(
            gray,
            map_x,
            map_y,
            interpolation=cv2.INTER_AREA,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return sampled

    def encode_2d(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Convert an RGB frame (H, W, 3) to a normalized 2D grayscale grid (gh, gw)."""
        if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
            raise ValueError(f"Expected RGB frame (H, W, 3), got shape {frame_rgb.shape}")

        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        if self.config.sampling_mode == "hex":
            sampled = self._sample_hex(gray)
        elif self.config.sampling_mode == "grid":
            sampled = cv2.resize(
                gray,
                (self.config.grid_width, self.config.grid_height),
                interpolation=cv2.INTER_AREA,
            )
        else:
            raise ValueError(f"Unsupported sampling_mode: {self.config.sampling_mode}")

        norm = sampled.astype(np.float32) / 255.0
        if self.config.normalize_zero_mean:
            norm = (norm - 0.5) * 2.0
        return norm

    def encode(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Encode an RGB Mario frame into a 1D afferent vector of shape (num_afferents,)."""
        grid = self.encode_2d(frame_rgb)
        flat = grid.reshape(-1)
        if self.config.binocular_duplication:
            flat = np.concatenate([flat, flat], axis=0)

        if self._exact_match:
            return flat.astype(np.float32, copy=False)

        assert self._projection_matrix is not None
        return (self._projection_matrix @ flat).astype(np.float32, copy=False)
