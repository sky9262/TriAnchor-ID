"""Minimal schema helpers for TriAnchor-ID identity capsules.

This file intentionally stores only lightweight metadata. Do not publish
private identity embeddings or reference face images without consent.
"""

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional


@dataclass
class IdentityCapsuleMetadata:
    """Metadata describing an extracted identity capsule."""

    subject_id: str
    embedding_dim: int = 512
    num_reference_images: int = 0
    embedding_model: str = "InsightFace buffalo_l / ArcFace-style embedding"
    geometry_source: str = "2D/3D landmarks"
    has_flame_shape: bool = False
    has_uv_texture: bool = False
    consent_confirmed: bool = False
    notes: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_public_release(files: List[str]) -> List[str]:
    """Return warnings for files that should usually not be public."""
    risky_ext = (".npy", ".npz", ".idcap")
    warnings = []
    for path in files:
        lower = path.lower()
        if lower.endswith(risky_ext):
            warnings.append(
                f"Sensitive identity artifact detected: {path}. "
                "Publish only with explicit subject consent."
            )
    return warnings
