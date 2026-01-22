"""
EdgeTrack Pooling Operations

Implements various RoI pooling strategies for feature extraction
from detector backbone feature maps.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align, roi_pool, ps_roi_align
from typing import Tuple, Optional


class RoIAlignPooling(nn.Module):
    """
    RoI Align pooling for EdgeTrack feature extraction.

    Uses bilinear interpolation to avoid quantization artifacts
    that occur with standard RoI pooling.

    Args:
        output_size: Spatial output size (height, width)
        spatial_scale: Scale factor for box coordinates
        sampling_ratio: Number of sampling points (-1 for adaptive)
        aligned: Use aligned corners (recommended: True)
    """

    def __init__(
        self,
        output_size: Tuple[int, int] = (4, 4),
        spatial_scale: float = 1.0 / 16,
        sampling_ratio: int = -1,
        aligned: bool = True,
    ):
        super().__init__()
        self.output_size = output_size
        self.spatial_scale = spatial_scale
        self.sampling_ratio = sampling_ratio
        self.aligned = aligned

    def forward(
        self,
        feature_map: torch.Tensor,
        boxes: torch.Tensor,
        batch_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Apply RoI Align pooling.

        Args:
            feature_map: Input feature map [B, C, H, W]
            boxes: Bounding boxes [N, 4] in (x1, y1, x2, y2) format
            batch_indices: Batch index for each box [N] (optional if B=1)

        Returns:
            Pooled features [N, C, output_h, output_w]
        """
        if batch_indices is None:
            batch_indices = torch.zeros(len(boxes), device=boxes.device)

        # Combine batch indices with boxes
        rois = torch.cat([
            batch_indices.unsqueeze(1),
            boxes
        ], dim=1)

        return roi_align(
            feature_map,
            rois,
            output_size=self.output_size,
            spatial_scale=self.spatial_scale,
            sampling_ratio=self.sampling_ratio,
            aligned=self.aligned,
        )


class AdaptiveFeaturePooling(nn.Module):
    """
    Adaptive feature pooling based on object scale.

    Selects appropriate feature pyramid level based on
    object size following FPN conventions.

    Args:
        feature_scales: Dict mapping layer names to spatial scales
        canonical_scale: Canonical object scale (default: 224)
        canonical_level: Canonical pyramid level (default: 4)
        pool_size: Output spatial size
    """

    def __init__(
        self,
        feature_scales: dict = None,
        canonical_scale: int = 224,
        canonical_level: int = 4,
        pool_size: Tuple[int, int] = (4, 4),
    ):
        super().__init__()

        self.feature_scales = feature_scales or {
            'P3': 1/8,
            'P4': 1/16,
            'P5': 1/32,
        }
        self.canonical_scale = canonical_scale
        self.canonical_level = canonical_level
        self.pool_size = pool_size

        # Create pooling for each level
        self.poolers = nn.ModuleDict({
            name: RoIAlignPooling(
                output_size=pool_size,
                spatial_scale=scale,
            )
            for name, scale in self.feature_scales.items()
        })

    def _compute_level(self, boxes: torch.Tensor) -> torch.Tensor:
        """
        Compute target FPN level for each box.

        Uses the formula from FPN paper:
        level = floor(canonical_level + log2(sqrt(wh) / canonical_scale))
        """
        widths = boxes[:, 2] - boxes[:, 0]
        heights = boxes[:, 3] - boxes[:, 1]
        areas = widths * heights
        scales = torch.sqrt(areas)

        levels = torch.floor(
            self.canonical_level + torch.log2(scales / self.canonical_scale + 1e-6)
        )

        # Clamp to valid range
        min_level = 3  # P3
        max_level = 5  # P5
        levels = torch.clamp(levels, min_level, max_level).long()

        return levels

    def forward(
        self,
        feature_maps: dict,
        boxes: torch.Tensor,
        batch_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Extract features with scale-adaptive level selection.

        Args:
            feature_maps: Dict mapping layer names to feature tensors
            boxes: Bounding boxes [N, 4]
            batch_indices: Batch indices [N]

        Returns:
            Pooled features [N, C, h, w]
        """
        if len(boxes) == 0:
            # Return empty tensor with correct shape
            sample_feat = list(feature_maps.values())[0]
            return torch.zeros(
                (0, sample_feat.shape[1], *self.pool_size),
                device=sample_feat.device
            )

        levels = self._compute_level(boxes)
        level_names = ['P3', 'P4', 'P5']

        # Pool from each level and combine
        outputs = torch.zeros(
            (len(boxes), list(feature_maps.values())[0].shape[1], *self.pool_size),
            device=boxes.device
        )

        for level_idx, level_name in enumerate(level_names):
            level_mask = (levels == (level_idx + 3))
            if not level_mask.any():
                continue

            level_boxes = boxes[level_mask]
            level_batch = batch_indices[level_mask] if batch_indices is not None else None

            pooled = self.poolers[level_name](
                feature_maps[level_name],
                level_boxes,
                level_batch
            )

            outputs[level_mask] = pooled

        return outputs


class GlobalAveragePooling(nn.Module):
    """
    Global average pooling with optional L2 normalization.

    Reduces spatial dimensions to 1x1 and produces
    a single descriptor vector per RoI.
    """

    def __init__(self, normalize: bool = True):
        super().__init__()
        self.normalize = normalize

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply global average pooling.

        Args:
            x: Input tensor [N, C, H, W]

        Returns:
            Pooled tensor [N, C]
        """
        pooled = F.adaptive_avg_pool2d(x, (1, 1))
        pooled = pooled.flatten(1)

        if self.normalize:
            pooled = F.normalize(pooled, p=2, dim=1)

        return pooled


class GeM(nn.Module):
    """
    Generalized Mean Pooling (GeM).

    Provides learnable pooling between average and max pooling,
    useful for fine-grained appearance matching.

    Args:
        p: Initial pooling power (default: 3.0)
        eps: Epsilon for numerical stability
        learnable: Whether p is learnable
    """

    def __init__(
        self,
        p: float = 3.0,
        eps: float = 1e-6,
        learnable: bool = True,
    ):
        super().__init__()
        self.eps = eps

        if learnable:
            self.p = nn.Parameter(torch.ones(1) * p)
        else:
            self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply GeM pooling.

        Args:
            x: Input tensor [N, C, H, W]

        Returns:
            Pooled tensor [N, C]
        """
        return F.adaptive_avg_pool2d(
            x.clamp(min=self.eps).pow(self.p),
            (1, 1)
        ).pow(1.0 / self.p).flatten(1)
