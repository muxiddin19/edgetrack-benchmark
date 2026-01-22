"""
BoT-SORT Tracker with EdgeTrack Integration

BoT-SORT adds camera motion compensation (CMC) to handle
moving camera scenarios. EdgeTrack features replace ReID.
"""

import numpy as np
from typing import Optional, List
import cv2

from .base import BaseTracker
from .deepsort import KalmanBoxTracker, DeepSORTTracker
from ..edgetrack.utils import FeatureBank


class BoTSORTTracker(DeepSORTTracker):
    """
    BoT-SORT tracker with camera motion compensation.

    Extends DeepSORT with:
    - Camera motion compensation (CMC) using sparse optical flow
    - EdgeTrack features for appearance matching

    Args:
        cmc_method: CMC method ('sparseOptFlow', 'orb', 'ecc')
        cmc_downscale: Downscale factor for CMC computation
    """

    def __init__(
        self,
        max_age: int = 30,
        n_init: int = 3,
        max_iou_distance: float = 0.7,
        max_cosine_distance: float = 0.4,
        nn_budget: int = 100,
        cmc_method: str = 'sparseOptFlow',
        cmc_downscale: int = 2,
    ):
        super().__init__(
            max_age=max_age,
            n_init=n_init,
            max_iou_distance=max_iou_distance,
            max_cosine_distance=max_cosine_distance,
            nn_budget=nn_budget,
        )

        self.cmc_method = cmc_method
        self.cmc_downscale = cmc_downscale
        self.prev_frame = None

    def update(
        self,
        detections: np.ndarray,
        scores: np.ndarray,
        features: Optional[np.ndarray] = None,
        frame: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Update tracker with camera motion compensation.

        Args:
            detections: Detection boxes [N, 4]
            scores: Detection scores [N]
            features: EdgeTrack features [N, D]
            frame: Current frame for CMC computation

        Returns:
            Active tracks [M, 5]
        """
        # Compute camera motion
        if frame is not None and self.prev_frame is not None:
            warp_matrix = self._compute_cmc(frame)
            if warp_matrix is not None:
                self._apply_cmc(warp_matrix)

        # Store frame for next iteration
        if frame is not None:
            self.prev_frame = frame.copy()

        # Standard DeepSORT update with EdgeTrack features
        return super().update(detections, scores, features)

    def _compute_cmc(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Compute camera motion compensation transform."""
        if self.cmc_method == 'sparseOptFlow':
            return self._sparse_optical_flow_cmc(frame)
        elif self.cmc_method == 'orb':
            return self._orb_cmc(frame)
        elif self.cmc_method == 'ecc':
            return self._ecc_cmc(frame)
        return None

    def _sparse_optical_flow_cmc(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Compute CMC using sparse optical flow."""
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        prev_gray = cv2.cvtColor(self.prev_frame, cv2.COLOR_BGR2GRAY)

        # Downscale
        h, w = gray.shape
        gray = cv2.resize(gray, (w // self.cmc_downscale, h // self.cmc_downscale))
        prev_gray = cv2.resize(prev_gray, (w // self.cmc_downscale, h // self.cmc_downscale))

        # Detect keypoints
        keypoints = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=1000,
            qualityLevel=0.01,
            minDistance=1,
            blockSize=3,
        )

        if keypoints is None or len(keypoints) < 4:
            return np.eye(2, 3, dtype=np.float32)

        # Compute optical flow
        matched_keypoints, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, gray, keypoints, None
        )

        # Filter matched points
        prev_points = keypoints[status.flatten() == 1]
        curr_points = matched_keypoints[status.flatten() == 1]

        if len(prev_points) < 4:
            return np.eye(2, 3, dtype=np.float32)

        # Estimate affine transform
        transform, _ = cv2.estimateAffinePartial2D(
            prev_points * self.cmc_downscale,
            curr_points * self.cmc_downscale,
        )

        return transform

    def _orb_cmc(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Compute CMC using ORB features."""
        orb = cv2.ORB_create(nfeatures=250)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        prev_gray = cv2.cvtColor(self.prev_frame, cv2.COLOR_BGR2GRAY)

        kp1, des1 = orb.detectAndCompute(prev_gray, None)
        kp2, des2 = orb.detectAndCompute(gray, None)

        if des1 is None or des2 is None:
            return np.eye(2, 3, dtype=np.float32)

        # Match features
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)

        if len(matches) < 4:
            return np.eye(2, 3, dtype=np.float32)

        # Extract matched points
        prev_pts = np.float32([kp1[m.queryIdx].pt for m in matches])
        curr_pts = np.float32([kp2[m.trainIdx].pt for m in matches])

        # Estimate transform
        transform, _ = cv2.estimateAffinePartial2D(prev_pts, curr_pts)

        return transform

    def _ecc_cmc(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Compute CMC using ECC algorithm."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        prev_gray = cv2.cvtColor(self.prev_frame, cv2.COLOR_BGR2GRAY)

        # Downscale
        h, w = gray.shape
        gray = cv2.resize(gray, (w // self.cmc_downscale, h // self.cmc_downscale))
        prev_gray = cv2.resize(prev_gray, (w // self.cmc_downscale, h // self.cmc_downscale))

        warp_matrix = np.eye(2, 3, dtype=np.float32)

        criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            100,
            0.001,
        )

        try:
            _, warp_matrix = cv2.findTransformECC(
                prev_gray, gray, warp_matrix, cv2.MOTION_EUCLIDEAN, criteria
            )
            # Scale back
            warp_matrix[0, 2] *= self.cmc_downscale
            warp_matrix[1, 2] *= self.cmc_downscale
        except cv2.error:
            pass

        return warp_matrix

    def _apply_cmc(self, warp_matrix: np.ndarray) -> None:
        """Apply camera motion compensation to all tracks."""
        for tracker in self.trackers:
            # Get current position
            x, y, s, r = tracker.kf.x[:4].flatten()

            # Convert to corner representation
            w = np.sqrt(s * r)
            h = s / (w + 1e-6)
            x1, y1 = x - w/2, y - h/2
            x2, y2 = x + w/2, y + h/2

            # Apply warp
            corners = np.array([
                [x1, y1, 1],
                [x2, y2, 1],
            ]).T

            warped = warp_matrix @ corners

            # Convert back to center representation
            x1, y1 = warped[0, 0], warped[1, 0]
            x2, y2 = warped[0, 1], warped[1, 1]

            w = x2 - x1
            h = y2 - y1
            x = x1 + w/2
            y = y1 + h/2
            s = w * h
            r = w / (h + 1e-6)

            # Update Kalman state
            tracker.kf.x[:4] = np.array([[x], [y], [s], [r]])
