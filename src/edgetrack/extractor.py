"""
EdgeTrack Feature Extractor

Extracts appearance descriptors from detector backbone feature maps
for efficient multi-object tracking without dedicated ReID networks.

Reference:
    Alikhanov et al., "LITE: Lightweight Integrated Tracking-Feature Extraction"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align, roi_pool
from typing import Optional, Tuple, List, Union
import numpy as np


class EdgeTrackExtractor(nn.Module):
    """
    EdgeTrack Feature Extractor

    Extracts appearance descriptors from YOLO backbone intermediate
    feature maps using RoI Align pooling and L2 normalization.

    Args:
        feature_layer: Feature pyramid layer to use ('P3', 'P4', 'P5')
        pool_size: RoI Align output spatial size (height, width)
        pool_type: Pooling method ('roi_align' or 'roi_pool')
        normalize: Normalization method ('l2', 'batch', or None)
        output_dim: Output descriptor dimension (None = use layer channels)

    Example:
        >>> extractor = EdgeTrackExtractor(feature_layer='P4', pool_size=(4, 4))
        >>> features = extractor.extract(backbone, detections, image_size)
    """

    # Layer configurations for different backbones
    LAYER_CONFIG = {
        'P3': {'stride': 8, 'yolov8_idx': 4, 'channels': 128},
        'P4': {'stride': 16, 'yolov8_idx': 6, 'channels': 256},
        'P5': {'stride': 32, 'yolov8_idx': 9, 'channels': 512},
    }

    def __init__(
        self,
        feature_layer: str = 'P4',
        pool_size: Tuple[int, int] = (4, 4),
        pool_type: str = 'roi_align',
        normalize: str = 'l2',
        output_dim: Optional[int] = None,
        spatial_scale: Optional[float] = None,
    ):
        super().__init__()

        if feature_layer not in self.LAYER_CONFIG:
            raise ValueError(f"feature_layer must be one of {list(self.LAYER_CONFIG.keys())}")

        self.feature_layer = feature_layer
        self.layer_config = self.LAYER_CONFIG[feature_layer]
        self.pool_size = pool_size
        self.pool_type = pool_type
        self.normalize = normalize

        # Compute spatial scale from stride
        self.spatial_scale = spatial_scale or (1.0 / self.layer_config['stride'])

        # Output projection if dimension reduction needed
        self.output_dim = output_dim
        if output_dim is not None:
            in_channels = self.layer_config['channels'] * pool_size[0] * pool_size[1]
            self.projection = nn.Linear(in_channels, output_dim)
        else:
            self.projection = None

        # Batch normalization if requested
        if normalize == 'batch':
            feat_dim = output_dim or self.layer_config['channels']
            self.bn = nn.BatchNorm1d(feat_dim)
        else:
            self.bn = None

    def extract_feature_map(
        self,
        backbone: nn.Module,
        image: torch.Tensor
    ) -> torch.Tensor:
        """
        Extract intermediate feature map from detector backbone.

        Args:
            backbone: YOLO backbone model
            image: Input image tensor [B, C, H, W]

        Returns:
            Feature map tensor [B, C, H', W']
        """
        # Hook to capture intermediate features
        features = {}

        def hook_fn(module, input, output):
            features['target'] = output

        # Register hook on target layer
        layer_idx = self.layer_config['yolov8_idx']
        target_layer = backbone[layer_idx]
        handle = target_layer.register_forward_hook(hook_fn)

        try:
            # Forward pass to trigger hook
            with torch.no_grad():
                _ = backbone(image)
            return features['target']
        finally:
            handle.remove()

    def extract(
        self,
        feature_map: torch.Tensor,
        boxes: Union[np.ndarray, torch.Tensor],
        image_size: Tuple[int, int],
    ) -> torch.Tensor:
        """
        Extract appearance descriptors for detected objects.

        Args:
            feature_map: Backbone feature map [B, C, H', W']
            boxes: Detection bounding boxes [N, 4] in (x1, y1, x2, y2) format
            image_size: Original image size (height, width)

        Returns:
            Appearance descriptors [N, D]
        """
        if len(boxes) == 0:
            return torch.zeros((0, self._get_output_dim()), device=feature_map.device)

        # Convert boxes to tensor if needed
        if isinstance(boxes, np.ndarray):
            boxes = torch.from_numpy(boxes).float()
        boxes = boxes.to(feature_map.device)

        # Scale boxes to feature map coordinates
        h, w = image_size
        stride = self.layer_config['stride']
        scaled_boxes = boxes.clone()
        scaled_boxes[:, [0, 2]] = boxes[:, [0, 2]] / stride
        scaled_boxes[:, [1, 3]] = boxes[:, [1, 3]] / stride

        # Add batch indices for roi_align (assuming single image)
        batch_indices = torch.zeros((len(boxes), 1), device=boxes.device)
        rois = torch.cat([batch_indices, scaled_boxes], dim=1)

        # Extract RoI features
        if self.pool_type == 'roi_align':
            pooled = roi_align(
                feature_map,
                rois,
                output_size=self.pool_size,
                spatial_scale=1.0,  # Already scaled boxes
                aligned=True
            )
        else:
            pooled = roi_pool(
                feature_map,
                rois,
                output_size=self.pool_size,
                spatial_scale=1.0
            )

        # Global average pooling
        descriptors = F.adaptive_avg_pool2d(pooled, (1, 1))
        descriptors = descriptors.flatten(1)

        # Optional projection
        if self.projection is not None:
            descriptors = self.projection(descriptors)

        # Normalization
        if self.normalize == 'l2':
            descriptors = F.normalize(descriptors, p=2, dim=1)
        elif self.normalize == 'batch' and self.bn is not None:
            descriptors = self.bn(descriptors)

        return descriptors

    def _get_output_dim(self) -> int:
        """Get output descriptor dimension."""
        if self.output_dim is not None:
            return self.output_dim
        return self.layer_config['channels']

    @torch.no_grad()
    def extract_from_yolo(
        self,
        model,
        image: torch.Tensor,
        boxes: Union[np.ndarray, torch.Tensor],
    ) -> torch.Tensor:
        """
        Convenience method to extract features from YOLO model.

        Args:
            model: Ultralytics YOLO model
            image: Input image tensor [B, C, H, W]
            boxes: Detection boxes [N, 4]

        Returns:
            Appearance descriptors [N, D]
        """
        # Get backbone (first part of model)
        backbone = model.model.model[:self.layer_config['yolov8_idx'] + 1]

        # Extract feature map
        feature_map = backbone(image)

        # Extract descriptors
        image_size = (image.shape[2], image.shape[3])
        return self.extract(feature_map, boxes, image_size)


class MultiScaleEdgeTrack(nn.Module):
    """
    Multi-scale EdgeTrack feature extractor.

    Fuses features from multiple pyramid levels for improved
    small object and occlusion handling.

    Args:
        layers: List of feature layers to fuse ('P3', 'P4', 'P5')
        fusion: Fusion method ('concat', 'add', 'attention')
        pool_size: RoI Align output size
    """

    def __init__(
        self,
        layers: List[str] = ['P3', 'P4'],
        fusion: str = 'concat',
        pool_size: Tuple[int, int] = (4, 4),
        normalize: str = 'l2',
    ):
        super().__init__()

        self.layers = layers
        self.fusion = fusion

        # Create extractor for each layer
        self.extractors = nn.ModuleDict({
            layer: EdgeTrackExtractor(
                feature_layer=layer,
                pool_size=pool_size,
                normalize=None  # Normalize after fusion
            )
            for layer in layers
        })

        self.normalize = normalize

        # Fusion projection
        if fusion == 'concat':
            total_dim = sum(
                EdgeTrackExtractor.LAYER_CONFIG[l]['channels']
                for l in layers
            )
            self.fusion_proj = nn.Linear(total_dim, 256)
        elif fusion == 'attention':
            self.attention = nn.MultiheadAttention(256, 4)

    def extract(
        self,
        feature_maps: dict,
        boxes: torch.Tensor,
        image_size: Tuple[int, int],
    ) -> torch.Tensor:
        """
        Extract and fuse multi-scale features.

        Args:
            feature_maps: Dict mapping layer names to feature tensors
            boxes: Detection boxes [N, 4]
            image_size: Original image size

        Returns:
            Fused descriptors [N, D]
        """
        # Extract from each scale
        scale_features = []
        for layer in self.layers:
            feat = self.extractors[layer].extract(
                feature_maps[layer],
                boxes,
                image_size
            )
            scale_features.append(feat)

        # Fuse features
        if self.fusion == 'concat':
            fused = torch.cat(scale_features, dim=1)
            fused = self.fusion_proj(fused)
        elif self.fusion == 'add':
            # Requires same dimensions
            fused = sum(scale_features) / len(scale_features)
        elif self.fusion == 'attention':
            stacked = torch.stack(scale_features, dim=0)
            fused, _ = self.attention(stacked, stacked, stacked)
            fused = fused.mean(dim=0)

        # Final normalization
        if self.normalize == 'l2':
            fused = F.normalize(fused, p=2, dim=1)

        return fused
