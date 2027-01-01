"""3D brain ROI mesh visualization and gameplay demo recording package."""

from visualizer.brain_viewer import (
    BrainActivationVisualizer,
    load_roi_meshes,
    navis_or_trimesh_to_pyvista,
    save_roi_meshes,
)
from visualizer.demo_recorder import (
    DemoFrameData,
    MarioBrainCompositeRenderer,
    compute_pathway_scores,
    normalize_roi_timeseries,
    save_gif,
    save_mp4,
)

__all__ = [
    "BrainActivationVisualizer",
    "DemoFrameData",
    "MarioBrainCompositeRenderer",
    "compute_pathway_scores",
    "load_roi_meshes",
    "navis_or_trimesh_to_pyvista",
    "normalize_roi_timeseries",
    "save_gif",
    "save_mp4",
    "save_roi_meshes",
]
