"""
ByteTrack with EdgeTrack Integration

ByteTrack is primarily motion-based, but EdgeTrack features can augment
the second-stage association of low-confidence detections.
"""

import numpy as np
from typing import Optional, List, Tuple
from scipy.optimize import linear_sum_assignment

from .base import BaseTracker
from .deepsort import KalmanBoxTracker
from ..edgetrack.utils import cosine_distance, iou_distance, FeatureBank


class ByteTracker(BaseTracker):
    """
    ByteTrack with optional EdgeTrack appearance features.

    ByteTrack's key innovation is two-stage association:
    1. High-confidence detections matched to tracks
    2. Low-confidence detections recover occluded tracks

    EdgeTrack features augment stage 2 for improved recovery.

    Args:
        track_high_thresh: High confidence threshold
        track_low_thresh: Low confidence threshold
        match_thresh: IoU matching threshold
        new_track_thresh: Minimum score for new track
        use_appearance: Use EdgeTrack features in stage 2
        appearance_weight: Weight for appearance vs IoU (0-1)
    """

    def __init__(
        self,
        track_high_thresh: float = 0.5,
        track_low_thresh: float = 0.1,
        match_thresh: float = 0.8,
        new_track_thresh: float = 0.6,
        max_age: int = 30,
        min_hits: int = 3,
        use_appearance: bool = True,
        appearance_weight: float = 0.3,
    ):
        super().__init__(max_age=max_age, min_hits=min_hits)

        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.match_thresh = match_thresh
        self.new_track_thresh = new_track_thresh
        self.use_appearance = use_appearance
        self.appearance_weight = appearance_weight

        self.trackers: List[KalmanBoxTracker] = []
        self.feature_bank = FeatureBank(
            max_size=50,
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
        Update tracker with ByteTrack two-stage association.

        Args:
            detections: Detection boxes [N, 4]
            scores: Detection scores [N]
            features: EdgeTrack features [N, D] (optional)

        Returns:
            Active tracks [M, 5]
        """
        self.frame_count += 1

        # Predict existing tracks
        for tracker in self.trackers:
            tracker.predict()

        # Split detections by confidence
        high_mask = scores >= self.track_high_thresh
        low_mask = (scores >= self.track_low_thresh) & ~high_mask

        high_dets = detections[high_mask]
        high_scores = scores[high_mask]
        high_features = features[high_mask] if features is not None else None

        low_dets = detections[low_mask]
        low_scores = scores[low_mask]
        low_features = features[low_mask] if features is not None else None

        # Get current track states
        track_boxes = np.array([t.get_state() for t in self.trackers])

        # Stage 1: Match high-confidence detections
        if len(high_dets) > 0 and len(self.trackers) > 0:
            matches1, unmatched_tracks, unmatched_dets1 = self._iou_match(
                track_boxes, high_dets, self.match_thresh
            )
        else:
            matches1 = []
            unmatched_tracks = list(range(len(self.trackers)))
            unmatched_dets1 = list(range(len(high_dets)))

        # Update matched tracks from stage 1
        for track_idx, det_idx in matches1:
            self.trackers[track_idx].update(high_dets[det_idx])
            if high_features is not None:
                self.feature_bank.update(
                    self.trackers[track_idx].id,
                    high_features[det_idx]
                )

        # Stage 2: Match low-confidence detections to remaining tracks
        remaining_tracks = [self.trackers[i] for i in unmatched_tracks]
        remaining_boxes = track_boxes[unmatched_tracks] if unmatched_tracks else np.zeros((0, 4))

        if len(low_dets) > 0 and len(remaining_tracks) > 0:
            if self.use_appearance and low_features is not None:
                matches2 = self._appearance_iou_match(
                    remaining_tracks,
                    remaining_boxes,
                    low_dets,
                    low_features,
                )
            else:
                matches2, _, _ = self._iou_match(
                    remaining_boxes, low_dets, self.match_thresh
                )
                matches2 = [(unmatched_tracks[m[0]], m[1]) for m in matches2]
        else:
            matches2 = []

        # Update matched tracks from stage 2
        for track_idx, det_idx in matches2:
            self.trackers[track_idx].update(low_dets[det_idx])
            if low_features is not None:
                self.feature_bank.update(
                    self.trackers[track_idx].id,
                    low_features[det_idx]
                )

        # Create new tracks from unmatched high-confidence detections
        matched_high = set(m[1] for m in matches1)
        for i in unmatched_dets1:
            if high_scores[i] >= self.new_track_thresh:
                tracker = KalmanBoxTracker(high_dets[i])
                self.trackers.append(tracker)
                if high_features is not None:
                    self.feature_bank.update(tracker.id, high_features[i])

        # Remove dead tracks
        self._remove_dead_tracks()

        return self._get_output()

    def _iou_match(
        self,
        track_boxes: np.ndarray,
        det_boxes: np.ndarray,
        threshold: float,
    ) -> Tuple[List, List, List]:
        """Standard IoU matching."""
        if len(track_boxes) == 0 or len(det_boxes) == 0:
            return [], list(range(len(track_boxes))), list(range(len(det_boxes)))

        cost = iou_distance(track_boxes, det_boxes)
        cost[cost > threshold] = 1e5

        row_idx, col_idx = linear_sum_assignment(cost)

        matches = []
        unmatched_tracks = list(range(len(track_boxes)))
        unmatched_dets = list(range(len(det_boxes)))

        for r, c in zip(row_idx, col_idx):
            if cost[r, c] < threshold:
                matches.append((r, c))
                unmatched_tracks.remove(r)
                unmatched_dets.remove(c)

        return matches, unmatched_tracks, unmatched_dets

    def _appearance_iou_match(
        self,
        tracks: List[KalmanBoxTracker],
        track_boxes: np.ndarray,
        det_boxes: np.ndarray,
        det_features: np.ndarray,
    ) -> List[Tuple[int, int]]:
        """
        Combined appearance and IoU matching for stage 2.

        This is where EdgeTrack adds value to ByteTrack:
        recovering occluded tracks using appearance similarity.
        """
        track_ids = [t.id for t in tracks]
        track_features = self.feature_bank.get_all(track_ids)

        if len(track_features) == 0:
            matches, _, _ = self._iou_match(track_boxes, det_boxes, self.match_thresh)
            return matches

        # Compute costs
        iou_cost = iou_distance(track_boxes, det_boxes)
        app_cost = cosine_distance(track_features, det_features)

        # Fuse costs
        cost = (1 - self.appearance_weight) * iou_cost + self.appearance_weight * app_cost
        cost[cost > self.match_thresh] = 1e5

        row_idx, col_idx = linear_sum_assignment(cost)

        matches = []
        for r, c in zip(row_idx, col_idx):
            if cost[r, c] < self.match_thresh:
                # Map back to original track indices
                original_idx = self.trackers.index(tracks[r])
                matches.append((original_idx, c))

        return matches

    def _remove_dead_tracks(self) -> None:
        """Remove tracks exceeding max age."""
        alive = []
        for tracker in self.trackers:
            if tracker.time_since_update <= self.max_age:
                alive.append(tracker)
            else:
                self.feature_bank.remove(tracker.id)
        self.trackers = alive

    def _get_output(self) -> np.ndarray:
        """Get confirmed tracks."""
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
