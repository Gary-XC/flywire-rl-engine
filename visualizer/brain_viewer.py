"""Real-time & static 3D Drosophila ROI brain activation visualizer powered by PyVista."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# Ensure Matplotlib uses a writable cache dir in sandboxed/container environments
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-flywire-rl")

import matplotlib as mpl
import numpy as np
import pyvista as pv

from connectome.neuprint_mcns import (
    load_roi_meshes,
    navis_or_trimesh_to_pyvista,
    save_roi_meshes,
)


class BrainActivationVisualizer:
    """Colors 3D Drosophila ROI meshes from per-step connectome activation tensors.

    Supports both:
      - Headless static snapshots (`render_static`) for checkpoints & verification.
      - Live real-time interactive updates (`open_live` / `update_activations` / `close`).
    """

    def __init__(
        self,
        roi_meshes: dict[str, pv.PolyData],
        *,
        cmap: str = "plasma",
        background_color: str = "#0d1117",
        opacity: float = 0.88,
        shell_mesh: pv.PolyData | None = None,
    ) -> None:
        if not roi_meshes:
            raise ValueError("BrainActivationVisualizer requires at least one ROI mesh")
        self.roi_meshes = {name: navis_or_trimesh_to_pyvista(m) for name, m in roi_meshes.items()}
        self.cmap_name = cmap
        self.cmap = mpl.colormaps[cmap]
        self.background_color = background_color
        self.opacity = float(opacity)
        self.shell_mesh = navis_or_trimesh_to_pyvista(shell_mesh) if shell_mesh is not None else None

        self._plotter: pv.Plotter | None = None
        self._actors: dict[str, Any] = {}
        self._last_colors: dict[str, tuple[float, float, float]] = {}
        self._base_camera_position: tuple[Any, Any, Any] | None = None

    def compute_roi_colors(
        self,
        roi_activations: dict[str, float],
        *,
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> tuple[dict[str, tuple[float, float, float]], float, float]:
        """Map ROI scalar activation values to RGB colors in `[0, 1]`."""
        values = [float(roi_activations.get(name, 0.0)) for name in self.roi_meshes]
        lo = float(min(values)) if vmin is None else float(vmin)
        hi = float(max(values)) if vmax is None else float(vmax)
        span = hi - lo

        colors: dict[str, tuple[float, float, float]] = {}
        for name in self.roi_meshes:
            val = float(roi_activations.get(name, lo))
            norm = 0.5 if span <= 1e-8 else float(np.clip((val - lo) / span, 0.0, 1.0))
            rgba = self.cmap(norm)
            colors[name] = (float(rgba[0]), float(rgba[1]), float(rgba[2]))
        return colors, lo, hi

    def _populate_plotter(
        self,
        plotter: pv.Plotter,
        roi_activations: dict[str, float],
        *,
        vmin: float | None = None,
        vmax: float | None = None,
        title: str | None = None,
        show_labels: bool = True,
    ) -> tuple[dict[str, Any], float, float]:
        colors, lo, hi = self.compute_roi_colors(roi_activations, vmin=vmin, vmax=vmax)
        self._last_colors = colors
        plotter.set_background(self.background_color)

        if self.shell_mesh is not None:
            plotter.add_mesh(
                self.shell_mesh,
                color="#8b949e",
                opacity=0.10,
                smooth_shading=True,
                name="__shell__",
            )

        actors: dict[str, Any] = {}
        label_points: list[np.ndarray] = []
        label_texts: list[str] = []

        for idx, (roi_name, mesh) in enumerate(self.roi_meshes.items()):
            act_val = float(roi_activations.get(roi_name, 0.0))
            mesh_copy = mesh.copy()
            mesh_copy.point_data["activation"] = np.full(
                mesh_copy.n_points, act_val, dtype=np.float32
            )
            actor = plotter.add_mesh(
                mesh_copy,
                scalars="activation",
                cmap=self.cmap_name,
                clim=[lo, hi if hi > lo else lo + 1e-4],
                opacity=self.opacity,
                ambient=0.25,
                diffuse=0.75,
                specular=0.15,
                smooth_shading=True,
                show_scalar_bar=(idx == 0),
                scalar_bar_args={
                    "title": "ROI Activation",
                    "color": "white",
                    "vertical": True,
                    "position_x": 0.86,
                    "position_y": 0.18,
                    "height": 0.64,
                }
                if idx == 0
                else None,
                name=roi_name,
            )
            actors[roi_name] = actor
            label_points.append(np.asarray(mesh_copy.center, dtype=np.float32))
            label_texts.append(f"{roi_name}: {act_val:.3f}")

        if show_labels and label_points:
            # Thin labels slightly when two ROI centroids nearly coincide to avoid overlap
            pts_arr = np.vstack(label_points)
            span = float(np.linalg.norm(pts_arr.max(axis=0) - pts_arr.min(axis=0)))
            min_sep = 0.055 * span
            kept_pts: list[np.ndarray] = []
            kept_texts: list[str] = []
            # Prioritize high-activation and distinct anatomical landmarks
            order = sorted(
                range(len(label_texts)),
                key=lambda i: float(roi_activations.get(list(self.roi_meshes.keys())[i], 0.0)),
                reverse=True,
            )
            for idx_lbl in order:
                pt = pts_arr[idx_lbl]
                if all(float(np.linalg.norm(pt - prev)) >= min_sep for prev in kept_pts):
                    kept_pts.append(pt)
                    kept_texts.append(label_texts[idx_lbl])

            plotter.add_point_labels(
                np.vstack(kept_pts),
                kept_texts,
                font_size=10,
                text_color="white",
                shape_color="#161b22",
                shape_opacity=0.76,
                point_size=0,
                always_visible=True,
            )

        if title:
            plotter.add_text(title, position="upper_left", font_size=12, color="white")

        plotter.view_xz()
        plotter.camera.elevation = 12.0
        plotter.camera.azimuth = -22.0
        # In Drosophila EM coordinates, Z increases ventrally/posteriorly; flip up-vector
        # so the brain sits above the Ventral Nerve Cord when anatomical scale is large.
        bounds = plotter.bounds
        if (bounds[5] - bounds[4]) > 1000.0:
            plotter.camera.up = (0.0, 0.0, -1.0)
        plotter.reset_camera()
        plotter.camera.zoom(1.06)
        return actors, lo, hi

    def render_static(
        self,
        roi_activations: dict[str, float],
        output_path: str | Path,
        *,
        title: str = "Drosophila MCNS Connectome — ROI Activations",
        window_size: tuple[int, int] = (1280, 900),
        vmin: float | None = None,
        vmax: float | None = None,
        show_labels: bool = True,
    ) -> tuple[Path, np.ndarray]:
        """Render a static offscreen PNG snapshot with ROI meshes colored by activation."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        pv.OFF_SCREEN = True
        plotter = pv.Plotter(off_screen=True, window_size=list(window_size))
        try:
            self._populate_plotter(
                plotter,
                roi_activations,
                vmin=vmin,
                vmax=vmax,
                title=title,
                show_labels=show_labels,
            )
            img = plotter.screenshot(filename=str(out), return_img=True)
        finally:
            plotter.close()

        return out, np.asarray(img)

    def open_live(
        self,
        initial_activations: dict[str, float] | None = None,
        *,
        title: str = "FlyWire-RL Live Brain Activity",
        window_size: tuple[int, int] = (1024, 768),
        off_screen: bool = False,
    ) -> None:
        """Open a persistent PyVista plotter window for live step-by-step ROI color updates."""
        if self._plotter is not None:
            self.close()
        self._plotter = pv.Plotter(off_screen=off_screen, window_size=list(window_size))
        init = initial_activations or {name: 0.0 for name in self.roi_meshes}
        self._actors, _, _ = self._populate_plotter(
            self._plotter,
            init,
            title=title,
            show_labels=off_screen,
        )
        self._base_camera_position = self._plotter.camera_position
        if not off_screen:
            self._plotter.show(interactive_update=True, auto_close=False)

    def open_offscreen(
        self,
        initial_activations: dict[str, float] | None = None,
        *,
        title: str | None = None,
        window_size: tuple[int, int] = (640, 540),
        vmin: float = 0.0,
        vmax: float = 1.0,
        show_labels: bool = True,
        label_values: bool = False,
    ) -> None:
        """Open a persistent offscreen PyVista plotter for fast multi-frame video/GIF rendering."""
        if self._plotter is not None:
            self.close()
        pv.OFF_SCREEN = True
        self._plotter = pv.Plotter(off_screen=True, window_size=list(window_size))
        self._plotter.set_background(self.background_color)

        init = initial_activations or {name: 0.0 for name in self.roi_meshes}
        colors, _, _ = self.compute_roi_colors(init, vmin=vmin, vmax=vmax)
        self._last_colors = colors

        if self.shell_mesh is not None:
            self._plotter.add_mesh(
                self.shell_mesh,
                color="#8b949e",
                opacity=0.10,
                smooth_shading=True,
                name="__shell__",
            )

        self._actors = {}
        for roi_name, mesh in self.roi_meshes.items():
            actor = self._plotter.add_mesh(
                mesh.copy(),
                color=colors[roi_name],
                opacity=self.opacity,
                ambient=0.25,
                diffuse=0.75,
                specular=0.18,
                smooth_shading=True,
                name=roi_name,
            )
            self._actors[roi_name] = actor

        if show_labels:
            pts_arr = np.vstack([np.asarray(m.center, dtype=np.float32) for m in self.roi_meshes.values()])
            names = list(self.roi_meshes.keys())
            span = float(np.linalg.norm(pts_arr.max(axis=0) - pts_arr.min(axis=0)))
            min_sep = 0.085 * max(span, 1.0)
            kept_pts: list[np.ndarray] = []
            kept_texts: list[str] = []
            landmark_priority = {
                "LO(R)": 0,
                "PVLP(R)": 1,
                "aL(R)": 2,
                "EB": 3,
                "GNG": 4,
                "LTct": 5,
                "bL(L)": 6,
                "PLP(R)": 7,
                "FB": 8,
            }
            order = sorted(range(len(names)), key=lambda i: landmark_priority.get(names[i], 100 + i))
            for idx_lbl in order:
                pt = pts_arr[idx_lbl]
                if all(float(np.linalg.norm(pt - prev)) >= min_sep for prev in kept_pts):
                    kept_pts.append(pt)
                    lbl = f"{names[idx_lbl]}: {init.get(names[idx_lbl], 0.0):.2f}" if label_values else names[idx_lbl]
                    kept_texts.append(lbl)
            if kept_pts:
                self._plotter.add_point_labels(
                    np.vstack(kept_pts),
                    kept_texts,
                    font_size=11,
                    text_color="white",
                    shape_color="#161b22",
                    shape_opacity=0.74,
                    point_size=0,
                    always_visible=True,
                )

        if title:
            self._plotter.add_text(title, position="upper_left", font_size=11, color="white")

        self._plotter.view_xz()
        self._plotter.camera.elevation = 12.0
        self._plotter.camera.azimuth = -22.0
        bounds = self._plotter.bounds
        if (bounds[5] - bounds[4]) > 1000.0:
            self._plotter.camera.up = (0.0, 0.0, -1.0)
        self._plotter.reset_camera()
        self._plotter.camera.zoom(1.06)
        self._base_camera_position = self._plotter.camera_position

    def render_frame_rgb(
        self,
        roi_activations: dict[str, float],
        *,
        vmin: float = 0.0,
        vmax: float = 1.0,
        azimuth_offset: float = 0.0,
    ) -> np.ndarray:
        """Update ROI mesh RGB colors directly on the persistent plotter and return RGB array."""
        if self._plotter is None:
            raise RuntimeError("Call open_offscreen() or open_live() before render_frame_rgb().")

        upper = vmax if vmax > vmin else vmin + 1e-4
        colors, _, _ = self.compute_roi_colors(roi_activations, vmin=vmin, vmax=upper)
        self._last_colors = colors

        for roi_name, actor in self._actors.items():
            val = float(np.clip(roi_activations.get(roi_name, vmin), vmin, upper))
            norm = (val - vmin) / (upper - vmin)
            prop = actor.GetProperty()
            prop.SetColor(*colors[roi_name])
            prop.SetOpacity(0.52 + 0.46 * norm)
            prop.SetAmbient(0.18 + 0.52 * norm)
            prop.SetDiffuse(0.75)

        if self._base_camera_position is not None:
            self._plotter.camera_position = self._base_camera_position
            if abs(azimuth_offset) > 1e-6:
                self._plotter.camera.azimuth += float(azimuth_offset)

        self._plotter.render()
        img = self._plotter.screenshot(return_img=True)
        return np.asarray(img, dtype=np.uint8)

    def update_activations(
        self,
        roi_activations: dict[str, float],
        *,
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> dict[str, tuple[float, float, float]]:
        """Update ROI mesh colors in an active plotter (or compute color mapping offline)."""
        colors, lo, hi = self.compute_roi_colors(roi_activations, vmin=vmin, vmax=vmax)
        self._last_colors = colors
        if self._plotter is not None:
            upper = hi if hi > lo else lo + 1e-4
            for roi_name, actor in self._actors.items():
                val = float(roi_activations.get(roi_name, lo))
                ds = actor.mapper.dataset
                ds.point_data["activation"] = np.full(ds.n_points, val, dtype=np.float32)
                actor.mapper.scalar_range = (lo, upper)
            self._plotter.update()
        return colors

    def close(self) -> None:
        """Close the active live plotter if open."""
        if self._plotter is not None:
            self._plotter.close()
            self._plotter = None
            self._actors.clear()
