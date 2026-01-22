"""
DeepSORT Tracker with EdgeTrack Integration

Replaces the dedicated ReID network with EdgeTrack feature extraction
from detector backbone, eliminating per-detection CNN inference overhead.
"""

import numpy as np
from typing import Optional, List
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment

from .base import BaseTracker
from ..edgetrack.utils import cosine_distance, iou_distance, FeatureBank


class KalmanBoxTracker:
    """
    Kalman filter for bounding box tracking.

    State: [x, y, s, r, vx, vy, vs]
    where (x, y) is center, s is scale (area), r is aspect ratio
    """
    count = 0

    def __init__(self, bbox: np.ndarray):
        """
        Initialize tracker with bounding box.

        Args:
            bbox: Initial box [x1, y1, x2, y2]
        """
        self.kf = KalmanFilter(dim_x=7, dim_z=4)

        # State transition matrix
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
        ])

        # Measurement matrix
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ])

        # Measurement noise
        self.kf.R[2:, 2:] *= 10.0

        # Process noise
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0

        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        # Initialize state
        self.kf.x[:4] = self._bbox_to_z(bbox)

        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

    def _bbox_to_z(self, bbox: np.ndarray) -> np.ndarray:
        """Convert [x1, y1, x2, y2] to [cx, cy, s, r]."""
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = bbox[0] + w / 2
        y = bbox[1] + h / 2
        s = w * h
        r = w / (h + 1e-6)
        return np.array([x, y, s, r]).reshape((4, 1))

    def _z_to_bbox(self, z: np.ndarray) -> np.ndarray:
        """Convert [cx, cy, s, r] to [x1, y1, x2, y2]."""
        w = np.sqrt(z[2] * z[3])
        h = z[2] / (w + 1e-6)
        return np.array([
            z[0] - w / 2,
            z[1] - h / 2,
            z[0] + w / 2,
            z[1] + h / 2,
        ]).flatten()

    def update(self, bbox: np.ndarray) -> None:
        """Update state with observed bbox."""
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(self._bbox_to_z(bbox))

    def predict(self) -> np.ndarray:
        """Predict next state."""
        if self.kf.x[6] + self.kf.x[2] <= 0:
            self.kf.x[6] *= 0.0

        self.kf.predict()
        self.age += 1

        if self.time_since_update > 0:
            self.hit_streak = 0

        self.time_since_update += 1
        self.history.append(self._z_to_bbox(self.kf.x))

        return self.history[-1]

    def get_state(self) -> np.ndarray:
        """Get current state as bbox."""
        return self._z_to_bbox(self.kf.x)


class DeepSORTTracker(BaseTracker):
    """
    DeepSORT tracker with EdgeTrack feature extraction.

    Uses cascade matching with appearance features from EdgeTrack
    instead of dedicated ReID network.

    Args:
        max_age: Maximum frames to keep alive
        n_init: Minimum hits before confirmation
        max_iou_distance: Maximum IoU distance for matching
        max_cosine_distance: Maximum cosine distance for appearance matching
        nn_budget: Maximum gallery size per track
    """

    def __init__(
        self,
        max_age: int = 30,
        n_init: int = 3,
        max_iou_distance: float = 0.7,
        max_cosine_distance: float = 0.4,
        nn_budget: int = 100,
    ):
        super().__init__(max_age=max_age, min_hits=n_init)

        self.max_iou_distance = max_iou_distance
        self.max_cosine_distance = max_cosine_distance
        self.nn_budget = nn_budget

        self.trackers: List[KalmanBoxTracker] = []
        self.feature_bank = FeatureBank(
            max_size=nn_budget,
            aggregation='ema',
            ema_alpha=0.9,
        )

    def update(
        self,
        detections: np.ndarray,
        scores: np.ndarray,
        features: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Update tracker with new detections.

        Args:
            detections: Detection boxes [N, 4]
            scores: Detection scores [N]
            features: EdgeTrack features [N, D]

        Returns:
            Active tracks [M, 5] as (track_id, x1, y1, x2, y2)
        """
        self.frame_count += 1

        # Predict existing tracks
        for tracker in self.trackers:
            tracker.predict()

        # Get track states
        track_boxes = np.array([t.get_state() for t in self.trackers])
        track_ids = [t.id for t in self.trackers]

        if len(detections) == 0:
            # No detections, just age tracks
            self._remove_dead_tracks()
            return self._get_output()

        # Cascade matching
        if features is not None and len(self.trackers) > 0:
            # Appearance-based matching for confirmed tracks
            confirmed_mask = np.array([
                t.time_since_update == 0 and t.hits >= self.min_hits
                for t in self.trackers
            ])

            if confirmed_mask.any():
                matches, unmatched_dets = self._appearance_matching(
                    track_boxes[confirmed_mask],
                    [tid for tid, m in zip(track_ids, confirmed_mask) if m],
                    detections,
                    features,
                )
            else:
                matches = []
                unmatched_dets = list(range(len(detections)))

            # IoU matching for remaining
            remaining_tracks = [
                i for i, m in enumerate(confirmed_mask) if not m
            ]
            if remaining_tracks and unmatched_dets:
                iou_matches, unmatched_dets = self._iou_matching(
                    track_boxes[remaining_tracks],
                    detections[unmatched_dets],
                    unmatched_dets,
                )
                matches.extend([
                    (remaining_tracks[tm], dm) for tm, dm in iou_matches
                ])
        else:
            # IoU-only matching
            matches, unmatched_dets = self._iou_matching(
                track_boxes, detections, list(range(len(detections)))
            )

        # Update matched tracks
        for track_idx, det_idx in matches:
            self.trackers[track_idx].update(detections[det_idx])
            if features is not None:
                self.feature_bank.update(
                    self.trackers[track_idx].id,
                    features[det_idx]
                )

        # Create new tracks for unmatched detections
        for det_idx in unmatched_dets:
            tracker = KalmanBoxTracker(detections[det_idx])
            self.trackers.append(tracker)
            if features is not None:
                self.feature_bank.update(tracker.id, features[det_idx])

        self._remove_dead_tracks()
        return self._get_output()

    def _appearance_matching(
        self,
        track_boxes: np.ndarray,
        track_ids: List[int],
        detections: np.ndarray,
        features: np.ndarray,
    ):
        """Match using appearance features."""
        # Get track features from bank
        track_features = self.feature_bank.get_all(track_ids)

        if len(track_features) == 0:
            return [], list(range(len(detections)))

        # Compute cost matrix
        cost_matrix = cosine_distance(track_features, features)

        # Apply threshold
        cost_matrix[cost_matrix > self.max_cosine_distance] = 1e5

        # Hungarian assignment
        row_indices, col_indices = linear_sum_assignment(cost_matrix)

        matches = []
        unmatched_dets = list(range(len(detections)))

        for row, col in zip(row_indices, col_indices):
            if cost_matrix[row, col] < self.max_cosine_distance:
                matches.append((row, col))
                unmatched_dets.remove(col)

        return matches, unmatched_dets

    def _iou_matching(
        self,
        track_boxes: np.ndarray,
        detections: np.ndarray,
        det_indices: List[int],
    ):
        """Match using IoU."""
        if len(track_boxes) == 0 or len(detections) == 0:
            return [], det_indices

        cost_matrix = iou_distance(track_boxes, detections)
        cost_matrix[cost_matrix > self.max_iou_distance] = 1e5

        row_indices, col_indices = linear_sum_assignment(cost_matrix)

        matches = []
        unmatched = list(det_indices)

        for row, col in zip(row_indices, col_indices):
            if cost_matrix[row, col] < self.max_iou_distance:
                matches.append((row, det_indices[col]))
                unmatched.remove(det_indices[col])

        return matches, unmatched

    def _remove_dead_tracks(self) -> None:
        """Remove tracks that exceeded max age."""
        alive_trackers = []
        for tracker in self.trackers:
            if tracker.time_since_update <= self.max_age:
                alive_trackers.append(tracker)
            else:
                self.feature_bank.remove(tracker.id)

        self.trackers = alive_trackers

    def _get_output(self) -> np.ndarray:
        """Get confirmed tracks as output."""
        outputs = []
        for tracker in self.trackers:
            if tracker.time_since_update == 0 and tracker.hits >= self.min_hits:
                bbox = tracker.get_state()
                outputs.append([tracker.id, *bbox])

        return np.array(outputs) if outputs else np.zeros((0, 5))

    def reset(self) -> None:
        """Reset tracker state."""
        self.trackers = []
        self.feature_bank.clear()
        self.frame_count = 0
        KalmanBoxTracker.count = 0
