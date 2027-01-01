"""Side-by-side Mario gameplay + live 3D Drosophila brain GIF/MP4 video composer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import matplotlib as mpl
import numpy as np
from PIL import Image, ImageDraw, ImageFont


PATHWAY_GROUPS: dict[str, tuple[str, ...]] = {
    "Optic Lobe": ("LO(R)", "LO(L)", "LOP(R)", "LOP(L)", "ME(R)", "ME(L)"),
    "Visual/Premotor": ("PVLP(R)", "PLP(R)", "AVLP(R)", "SPS(R)", "VES(R)", "AOTU(R)"),
    "Mushroom Body": ("aL(R)", "aL(L)", "bL(R)", "bL(L)", "b'L(R)", "b'L(L)", "gL(R)", "gL(L)", "CA(R)", "PED(R)"),
    "Central Complex": ("EB", "FB", "PB", "NO"),
    "VNC / Motor": ("GNG", "LTct", "IntTct", "LegNp(T1)(R)", "LegNp(T2)(R)", "WTct(UTct-T2)(R)", "ANm"),
}

PATHWAY_COLORS: dict[str, tuple[int, int, int]] = {
    "Optic Lobe": (88, 166, 255),
    "Visual/Premotor": (210, 120, 255),
    "Mushroom Body": (255, 196, 61),
    "Central Complex": (255, 123, 84),
    "VNC / Motor": (63, 214, 140),
}

ACTION_LABELS: dict[int, str] = {
    0: "NOOP",
    1: "RIGHT",
    2: "RIGHT + JUMP",
    3: "RIGHT + RUN",
    4: "RIGHT + RUN + JUMP",
    5: "JUMP",
    6: "LEFT",
}


def _load_font(size: int, *, bold: bool = False, mono: bool = False) -> ImageFont.ImageFont:
    candidates: list[str]
    if mono:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        ]
    else:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/msttcorefonts/arialbd.ttf" if bold else "/usr/share/fonts/truetype/msttcorefonts/arial.ttf",
        ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def normalize_roi_timeseries(
    raw_frames: Sequence[dict[str, float]],
    *,
    smooth_alpha: float = 0.45,
    low_pct: float = 5.0,
    high_pct: float = 95.0,
) -> list[dict[str, float]]:
    """Convert raw per-step ROI firing traces into calcium-imaging style `[0, 1]` dynamics.

    Normalizes each ROI against its own episode baseline range (5th-95th percentile)
    and applies gentle EMA smoothing so temporal activation waves across Optic Lobe,
    Central Brain, Mushroom Body, Central Complex, and VNC are clearly visible.
    """
    if not raw_frames:
        return []
    roi_names = sorted(raw_frames[0].keys())
    matrix = np.array(
        [[float(frame.get(r, 0.0)) for r in roi_names] for frame in raw_frames],
        dtype=np.float32,
    )  # [T, R]

    # Per-ROI percentile normalization (handles different resting tones across neuropils)
    lo = np.percentile(matrix, low_pct, axis=0, keepdims=True)
    hi = np.percentile(matrix, high_pct, axis=0, keepdims=True)
    span = np.where((hi - lo) > 1e-7, hi - lo, 1.0)
    norm = np.clip((matrix - lo) / span, 0.0, 1.0)

    # Mild exponential smoothing for crisp video readability without hiding transients
    alpha = float(np.clip(smooth_alpha, 0.05, 1.0))
    smoothed = np.zeros_like(norm)
    smoothed[0] = norm[0]
    for t in range(1, len(raw_frames)):
        smoothed[t] = alpha * norm[t] + (1.0 - alpha) * smoothed[t - 1]

    return [
        {r: float(smoothed[t, j]) for j, r in enumerate(roi_names)}
        for t in range(len(raw_frames))
    ]


def compute_pathway_scores(roi_norm: dict[str, float]) -> dict[str, float]:
    """Aggregate normalized ROI scores into the 5 major Drosophila functional circuits."""
    scores: dict[str, float] = {}
    for label, rois in PATHWAY_GROUPS.items():
        vals = [roi_norm[r] for r in rois if r in roi_norm]
        scores[label] = float(np.mean(vals)) if vals else 0.0
    return scores


@dataclass(frozen=True)
class DemoFrameData:
    """Single recorded gameplay timestep paired with neural activations."""

    step: int
    mario_rgb: np.ndarray  # [240, 256, 3] uint8
    eye_grid_2d: np.ndarray  # [28, 28] float32 in [0, 1]
    action: int
    reward: float
    cumulative_reward: float
    x_pos: int
    roi_norm: dict[str, float]


class MarioBrainCompositeRenderer:
    """Composes crisp side-by-side Mario + live 3D MCNS brain frames and exports GIF/MP4."""

    def __init__(
        self,
        *,
        width: int = 1040,
        height: int = 540,
        dataset_label: str = "male-cns:v1.0.1",
        num_nodes: int = 596,
        num_edges: int = 12339,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.dataset_label = dataset_label
        self.num_nodes = int(num_nodes)
        self.num_edges = int(num_edges)

        self.font_title = _load_font(17, bold=True)
        self.font_sub = _load_font(12, bold=False)
        self.font_label = _load_font(12, bold=True)
        self.font_mono = _load_font(12, bold=True, mono=True)
        self.font_small = _load_font(11, bold=False, mono=True)

        self.bg = (13, 17, 23)
        self.card = (22, 27, 34)
        self.border = (48, 54, 61)
        self.text_primary = (240, 246, 252)
        self.text_muted = (139, 148, 158)

    def compose_frame(self, frame: DemoFrameData, brain_rgb: np.ndarray) -> np.ndarray:
        """Render a single side-by-side composite RGB frame `[H, W, 3]`."""
        canvas = Image.new("RGB", (self.width, self.height), self.bg)
        draw = ImageDraw.Draw(canvas)

        # Header banner
        header_h = 44
        draw.rectangle([0, 0, self.width, header_h], fill=(18, 23, 30))
        draw.line([0, header_h, self.width, header_h], fill=self.border, width=1)
        draw.text(
            (16, 11),
            "FlyWire-RL  |  Drosophila Connectome Playing Super Mario Bros",
            font=self.font_title,
            fill=self.text_primary,
        )
        meta_text = f"{self.dataset_label}  •  {self.num_nodes} neurons  •  {self.num_edges:,} synapses"
        bbox = draw.textbbox((0, 0), meta_text, font=self.font_sub)
        draw.text(
            (self.width - (bbox[2] - bbox[0]) - 16, 15),
            meta_text,
            font=self.font_sub,
            fill=self.text_muted,
        )

        # Layout coordinates (scales cleanly across canvas resolutions)
        pad = 14
        top_y = header_h + pad
        left_w = int(round(0.435 * self.width))
        right_x = pad + left_w + pad
        right_w = self.width - right_x - pad
        body_h = self.height - top_y - pad

        # --- LEFT PANEL: Mario Telemetry Bar + Sharp Pixel-Art Gameplay ---
        mario_w = left_w
        mario_h = int(round(0.666 * body_h))
        draw.rounded_rectangle(
            [pad - 1, top_y - 1, pad + mario_w + 1, top_y + mario_h + 1],
            radius=8,
            fill=self.card,
            outline=self.border,
            width=1,
        )
        # Dedicated top telemetry strip inside Mario card (keeps NES score HUD unobstructed)
        strip_h = 32
        action_name = ACTION_LABELS.get(frame.action, f"ACT {frame.action}")
        badge_bg = (31, 111, 235) if "JUMP" in action_name else (35, 134, 54) if "RIGHT" in action_name else (64, 70, 80)
        draw.rounded_rectangle([pad + 8, top_y + 5, pad + 186, top_y + 27], radius=5, fill=badge_bg)
        draw.text((pad + 16, top_y + 9), f"NES: {action_name}", font=self.font_small, fill=(255, 255, 255))

        stat_str = f"X:{frame.x_pos:4d}   R:{frame.cumulative_reward:+6.1f}"
        sb = draw.textbbox((0, 0), stat_str, font=self.font_small)
        sw = sb[2] - sb[0]
        draw.text((pad + mario_w - sw - 12, top_y + 9), stat_str, font=self.font_small, fill=self.text_primary)

        # Preserve 256x240 aspect cleanly beneath the strip
        avail_h = mario_h - strip_h - 6
        scale = min((mario_w - 12) / 256.0, avail_h / 240.0)
        mw = int(round(256 * scale))
        mh = int(round(240 * scale))
        mario_resized = cv2.resize(frame.mario_rgb, (mw, mh), interpolation=cv2.INTER_NEAREST)
        mx = pad + (mario_w - mw) // 2
        my = top_y + strip_h + (avail_h - mh) // 2
        canvas.paste(Image.fromarray(mario_resized), (mx, my))
        draw.rectangle([mx, my, mx + mw, my + mh], outline=self.border, width=1)

        # --- LEFT BOTTOM CARD: Ommatidia Retina + Live 5-Pathway Activity Bars ---
        bot_y = top_y + mario_h + 10
        bot_h = body_h - mario_h - 10
        draw.rounded_rectangle(
            [pad - 1, bot_y - 1, pad + left_w + 1, bot_y + bot_h + 1],
            radius=8,
            fill=self.card,
            outline=self.border,
            width=1,
        )

        # 28x28 Ommatidia eye preview on the left side of bottom card
        eye_size = min(116, bot_h - 34)
        eye_x = pad + 12
        eye_y = bot_y + 24
        draw.text((eye_x, bot_y + 7), "Ommatidia (28x28)", font=self.font_small, fill=self.text_muted)
        eye_u8 = np.clip(frame.eye_grid_2d * 255.0, 0, 255).astype(np.uint8)
        eye_rgb = cv2.applyColorMap(eye_u8, cv2.COLORMAP_INFERNO)
        eye_rgb = cv2.cvtColor(eye_rgb, cv2.COLOR_BGR2RGB)
        eye_big = cv2.resize(eye_rgb, (eye_size, eye_size), interpolation=cv2.INTER_NEAREST)
        canvas.paste(Image.fromarray(eye_big), (eye_x, eye_y))
        draw.rectangle([eye_x, eye_y, eye_x + eye_size, eye_y + eye_size], outline=self.border, width=1)

        # Live circuit firing bars on the right side of bottom card
        bar_x = eye_x + eye_size + 16
        bar_w = pad + left_w - bar_x - 14
        draw.text((bar_x, bot_y + 7), "Live Circuit Activation (ΔF/F)", font=self.font_small, fill=self.text_muted)
        pathways = compute_pathway_scores(frame.roi_norm)
        row_h = max(21, (bot_h - 30) // max(len(pathways), 1))
        for idx, (pname, pval) in enumerate(pathways.items()):
            ry = bot_y + 26 + idx * row_h
            color = PATHWAY_COLORS.get(pname, (200, 200, 200))
            draw.text((bar_x, ry), pname, font=self.font_small, fill=self.text_primary)
            val_txt = f"{int(round(pval * 100)):3d}%"
            vb = draw.textbbox((0, 0), val_txt, font=self.font_small)
            draw.text((bar_x + bar_w - (vb[2] - vb[0]), ry), val_txt, font=self.font_small, fill=color)
            track_y = ry + 14
            track_h = 5
            draw.rounded_rectangle([bar_x, track_y, bar_x + bar_w, track_y + track_h], radius=3, fill=(33, 38, 45))
            fill_w = max(4, int(round(bar_w * float(np.clip(pval, 0.0, 1.0)))))
            draw.rounded_rectangle([bar_x, track_y, bar_x + fill_w, track_y + track_h], radius=3, fill=color)

        # --- RIGHT PANEL: Live 3D Drosophila MCNS Brain + Crisp Plasma Colorbar ---
        draw.rounded_rectangle(
            [right_x - 1, top_y - 1, right_x + right_w + 1, top_y + body_h + 1],
            radius=8,
            fill=self.bg,
            outline=self.border,
            width=1,
        )
        cbar_area_w = 72
        brain_view_w = right_w - cbar_area_w - 4
        brain_resized = cv2.resize(
            brain_rgb,
            (brain_view_w, body_h - 4),
            interpolation=cv2.INTER_AREA,
        )
        canvas.paste(Image.fromarray(brain_resized), (right_x + 2, top_y + 2))

        # Crisp custom plasma vertical colorbar on right margin of brain card
        cb_w = 14
        cb_h = body_h - 108
        cb_x = right_x + right_w - cbar_area_w + 8
        cb_y = top_y + 62
        cmap = mpl.colormaps["plasma"]
        grad_vals = np.linspace(1.0, 0.0, cb_h)
        grad_rgb = (cmap(grad_vals)[:, :3] * 255.0).astype(np.uint8)
        grad_img = np.repeat(grad_rgb[:, None, :], cb_w, axis=1)
        canvas.paste(Image.fromarray(grad_img), (cb_x, cb_y))
        draw.rectangle([cb_x, cb_y, cb_x + cb_w, cb_y + cb_h], outline=self.border, width=1)

        draw.text((cb_x - 4, cb_y - 26), "ΔF/F", font=self.font_label, fill=self.text_primary)
        for frac, lbl in ((0.0, "100%"), (0.5, "50%"), (1.0, "0%")):
            ly = cb_y + int(round(frac * cb_h)) - 6
            draw.text((cb_x + cb_w + 6, ly), lbl, font=self.font_small, fill=self.text_muted)

        # Overlay compact title inside top-left of 3D brain card
        draw.rounded_rectangle([right_x + 10, top_y + 10, right_x + 292, top_y + 34], radius=5, fill=(22, 27, 34), outline=self.border, width=1)
        draw.text(
            (right_x + 18, top_y + 15),
            f"Live 3D MCNS Brain  •  Step {frame.step:03d}",
            font=self.font_label,
            fill=self.text_primary,
        )
        return np.asarray(canvas, dtype=np.uint8)


def save_gif(
    frames_rgb: Sequence[np.ndarray],
    output_path: str | Path,
    *,
    fps: float = 12.0,
    max_colors: int = 128,
) -> Path:
    """Save an optimized, GitHub-friendly looping animated GIF from RGB frames."""
    if not frames_rgb:
        raise ValueError("Cannot save GIF with zero frames")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(round(1000.0 / max(fps, 1.0)))

    # Build a shared global palette from sampled frames for flicker-free colors & small file size
    sample_indices = np.linspace(0, len(frames_rgb) - 1, min(12, len(frames_rgb)), dtype=int)
    strip = np.concatenate([frames_rgb[i] for i in sample_indices], axis=0)
    palette_img = Image.fromarray(strip).quantize(colors=max_colors, method=Image.Quantize.MEDIANCUT)

    pil_frames = [
        Image.fromarray(f).quantize(palette=palette_img, dither=Image.Dither.FLOYDSTEINBERG)
        for f in frames_rgb
    ]
    pil_frames[0].save(
        out,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out


def save_mp4(
    frames_rgb: Sequence[np.ndarray],
    output_path: str | Path,
    *,
    fps: float = 12.0,
) -> Path:
    """Save an MP4 video from RGB frames using OpenCV."""
    if not frames_rgb:
        raise ValueError("Cannot save MP4 with zero frames")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames_rgb[0].shape
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, float(fps), (w, h))
    try:
        for frame in frames_rgb:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    return out
