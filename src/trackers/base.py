"""
Base tracker interface for EdgeTrack integration.
"""

from abc import ABC, abstractmethod
import numpy as np
from typing import Optional, List, Tuple


class BaseTracker(ABC):
    """
    Abstract base class for trackers with EdgeTrack integration.

    All tracker implementations should inherit from this class
    and implement the required methods.
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
    ):
        """
        Initialize tracker.

        Args:
            max_age: Maximum frames to keep alive without detection
            min_hits: Minimum hits before track is confirmed
            iou_threshold: IoU threshold for association
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.frame_count = 0

    @abstractmethod
    def update(
        self,
        detections: np.ndarray,
        scores: np.ndarray,
        features: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Update tracker with new detections.

        Args:
            detections: Detection boxes [N, 4] in (x1, y1, x2, y2)
            scores: Detection confidence scores [N]
            features: EdgeTrack appearance features [N, D]

        Returns:
            Active tracks [M, 5] as (track_id, x1, y1, x2, y2)
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset tracker state."""
        pass

    def increment_age(self) -> None:
        """Increment frame counter."""
        self.frame_count += 1
