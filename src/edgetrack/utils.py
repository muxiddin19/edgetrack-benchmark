"""
EdgeTrack Utility Functions

Common utilities for feature processing, distance computation,
and descriptor management.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Union, Optional, Tuple
from scipy.optimize import linear_sum_assignment


def normalize_features(
    features: Union[np.ndarray, torch.Tensor],
    method: str = 'l2',
    axis: int = -1,
) -> Union[np.ndarray, torch.Tensor]:
    """
    Normalize feature vectors.

    Args:
        features: Feature array [N, D]
        method: Normalization method ('l2', 'l1', 'max', 'minmax')
        axis: Axis along which to normalize

    Returns:
        Normalized features
    """
    is_numpy = isinstance(features, np.ndarray)

    if is_numpy:
        features = torch.from_numpy(features)

    if method == 'l2':
        result = F.normalize(features, p=2, dim=axis)
    elif method == 'l1':
        result = F.normalize(features, p=1, dim=axis)
    elif method == 'max':
        max_val = features.abs().max(dim=axis, keepdim=True)[0]
        result = features / (max_val + 1e-8)
    elif method == 'minmax':
        min_val = features.min(dim=axis, keepdim=True)[0]
        max_val = features.max(dim=axis, keepdim=True)[0]
        result = (features - min_val) / (max_val - min_val + 1e-8)
    else:
        raise ValueError(f"Unknown normalization method: {method}")

    if is_numpy:
        result = result.numpy()

    return result


def cosine_distance(
    features1: Union[np.ndarray, torch.Tensor],
    features2: Union[np.ndarray, torch.Tensor],
) -> Union[np.ndarray, torch.Tensor]:
    """
    Compute pairwise cosine distances.

    Args:
        features1: First feature set [N, D]
        features2: Second feature set [M, D]

    Returns:
        Distance matrix [N, M] where values in [0, 2]
    """
    is_numpy = isinstance(features1, np.ndarray)

    if is_numpy:
        features1 = torch.from_numpy(features1)
        features2 = torch.from_numpy(features2)

    # Normalize
    features1 = F.normalize(features1, p=2, dim=1)
    features2 = F.normalize(features2, p=2, dim=1)

    # Compute cosine similarity
    similarity = torch.mm(features1, features2.t())

    # Convert to distance
    distance = 1 - similarity

    if is_numpy:
        distance = distance.numpy()

    return distance


def euclidean_distance(
    features1: Union[np.ndarray, torch.Tensor],
    features2: Union[np.ndarray, torch.Tensor],
) -> Union[np.ndarray, torch.Tensor]:
    """
    Compute pairwise Euclidean distances.

    Args:
        features1: First feature set [N, D]
        features2: Second feature set [M, D]

    Returns:
        Distance matrix [N, M]
    """
    is_numpy = isinstance(features1, np.ndarray)

    if is_numpy:
        features1 = torch.from_numpy(features1)
        features2 = torch.from_numpy(features2)

    # Squared Euclidean distance
    dist = torch.cdist(features1, features2, p=2)

    if is_numpy:
        dist = dist.numpy()

    return dist


def iou_distance(
    boxes1: np.ndarray,
    boxes2: np.ndarray,
) -> np.ndarray:
    """
    Compute IoU-based distance matrix.

    Args:
        boxes1: First box set [N, 4] in (x1, y1, x2, y2)
        boxes2: Second box set [M, 4]

    Returns:
        Distance matrix [N, M] where distance = 1 - IoU
    """
    # Compute IoU
    x1 = np.maximum(boxes1[:, 0:1], boxes2[:, 0].T)
    y1 = np.maximum(boxes1[:, 1:2], boxes2[:, 1].T)
    x2 = np.minimum(boxes1[:, 2:3], boxes2[:, 2].T)
    y2 = np.minimum(boxes1[:, 3:4], boxes2[:, 3].T)

    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    union = area1[:, None] + area2[None, :] - intersection

    iou = intersection / (union + 1e-8)

    return 1 - iou


def fuse_score(
    cost_matrix: np.ndarray,
    detection_scores: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Fuse appearance cost with detection confidence.

    Args:
        cost_matrix: Appearance distance matrix [N, M]
        detection_scores: Detection confidence scores [M]
        alpha: Fusion weight (0 = only appearance, 1 = only confidence)

    Returns:
        Fused cost matrix [N, M]
    """
    # Score complement (lower is better)
    score_cost = 1 - detection_scores[None, :]

    # Weighted fusion
    fused = (1 - alpha) * cost_matrix + alpha * score_cost

    return fused


def linear_assignment(
    cost_matrix: np.ndarray,
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform linear assignment with threshold.

    Args:
        cost_matrix: Cost matrix [N, M]
        threshold: Maximum cost for valid assignment

    Returns:
        matches: Matched pairs [K, 2]
        unmatched_rows: Unmatched row indices
        unmatched_cols: Unmatched column indices
    """
    if cost_matrix.size == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(cost_matrix.shape[0]),
            np.arange(cost_matrix.shape[1]),
        )

    # Hungarian algorithm
    row_indices, col_indices = linear_sum_assignment(cost_matrix)

    # Filter by threshold
    mask = cost_matrix[row_indices, col_indices] < threshold
    matches = np.stack([row_indices[mask], col_indices[mask]], axis=1)

    # Find unmatched
    unmatched_rows = np.setdiff1d(np.arange(cost_matrix.shape[0]), matches[:, 0])
    unmatched_cols = np.setdiff1d(np.arange(cost_matrix.shape[1]), matches[:, 1])

    return matches, unmatched_rows, unmatched_cols


class FeatureBank:
    """
    Feature bank for storing and updating track appearance features.

    Maintains a rolling buffer of features for each track,
    supporting various aggregation strategies.

    Args:
        max_size: Maximum features per track
        aggregation: Aggregation method ('mean', 'ema', 'last')
        ema_alpha: EMA decay factor (for 'ema' aggregation)
    """

    def __init__(
        self,
        max_size: int = 100,
        aggregation: str = 'ema',
        ema_alpha: float = 0.9,
    ):
        self.max_size = max_size
        self.aggregation = aggregation
        self.ema_alpha = ema_alpha

        self.features = {}  # track_id -> list of features
        self.smooth_features = {}  # track_id -> aggregated feature

    def update(
        self,
        track_id: int,
        feature: np.ndarray,
    ) -> None:
        """
        Update feature bank with new observation.

        Args:
            track_id: Track identifier
            feature: New feature vector [D]
        """
        if track_id not in self.features:
            self.features[track_id] = []
            self.smooth_features[track_id] = feature.copy()

        # Add to buffer
        self.features[track_id].append(feature)
        if len(self.features[track_id]) > self.max_size:
            self.features[track_id].pop(0)

        # Update smooth feature
        if self.aggregation == 'mean':
            self.smooth_features[track_id] = np.mean(
                self.features[track_id], axis=0
            )
        elif self.aggregation == 'ema':
            self.smooth_features[track_id] = (
                self.ema_alpha * self.smooth_features[track_id] +
                (1 - self.ema_alpha) * feature
            )
        elif self.aggregation == 'last':
            self.smooth_features[track_id] = feature

    def get(self, track_id: int) -> Optional[np.ndarray]:
        """Get aggregated feature for track."""
        return self.smooth_features.get(track_id)

    def get_all(self, track_ids: list) -> np.ndarray:
        """Get features for multiple tracks."""
        features = []
        for tid in track_ids:
            feat = self.get(tid)
            if feat is not None:
                features.append(feat)
        return np.stack(features) if features else np.zeros((0, 256))

    def remove(self, track_id: int) -> None:
        """Remove track from bank."""
        self.features.pop(track_id, None)
        self.smooth_features.pop(track_id, None)

    def clear(self) -> None:
        """Clear all features."""
        self.features.clear()
        self.smooth_features.clear()
