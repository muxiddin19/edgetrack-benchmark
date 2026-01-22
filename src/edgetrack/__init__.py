"""
EdgeTrack: Feature Reuse for Efficient Multi-Object Tracking

This module implements the EdgeTrack feature extraction paradigm,
which harvests appearance descriptors from detector intermediate
feature maps for efficient multi-object tracking on edge devices.
"""

from .extractor import EdgeTrackExtractor
from .pooling import RoIAlignPooling, AdaptiveFeaturePooling
from .utils import cosine_distance, normalize_features

__version__ = "1.0.0"
__author__ = "EdgeTrack Team"

__all__ = [
    "EdgeTrackExtractor",
    "RoIAlignPooling",
    "AdaptiveFeaturePooling",
    "cosine_distance",
    "normalize_features",
]
