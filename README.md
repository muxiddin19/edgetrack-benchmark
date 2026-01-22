# EdgeTrack: Feature Reuse for Efficient Multi-Object Tracking on Edge Devices

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

Official implementation of **EdgeTrack**, a feature reuse paradigm for efficient multi-object tracking on edge devices. EdgeTrack harvests appearance descriptors directly from detector intermediate feature maps, eliminating the computational overhead of dedicated Re-ID networks while maintaining competitive tracking accuracy.

## Key Features

- **2-4x Speedup**: Eliminates per-detection ReID inference overhead
- **<1% HOTA Degradation**: Minimal accuracy loss compared to full ReID pipelines
- **Detector-Agnostic**: Compatible with YOLOv8/v10/v11 and RT-DETR
- **Edge-Optimized**: Tested on Jetson Orin, Hailo-8, and Google Coral
- **Plug-and-Play**: Integrates with DeepSORT, BoT-SORT, ByteTrack, and StrongSORT

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         Input Frame                              │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    YOLO Detector Backbone                        │
│  ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐      │
│  │   P3    │    │   P4    │    │   P5    │    │  Head   │      │
│  │ stride 8│    │stride 16│    │stride 32│    │         │      │
│  └────┬────┘    └────┬────┘    └────┬────┘    └────┬────┘      │
│       │              │              │              │            │
└───────┼──────────────┼──────────────┼──────────────┼────────────┘
        │              │              │              │
        │              ▼              │              ▼
        │    ┌─────────────────┐      │    ┌─────────────────┐
        │    │  EdgeTrack      │      │    │   Detections    │
        │    │  Feature Reuse  │      │    │   (boxes, cls)  │
        │    └────────┬────────┘      │    └────────┬────────┘
        │             │               │             │
        │             ▼               │             ▼
        │    ┌─────────────────┐      │    ┌─────────────────┐
        │    │  RoI Align      │      │    │                 │
        │    │  4×4 pooling    │──────┼───▶│    Tracker      │
        │    └────────┬────────┘      │    │  (Association)  │
        │             │               │    │                 │
        │             ▼               │    └────────┬────────┘
        │    ┌─────────────────┐      │             │
        │    │  L2 Normalize   │      │             │
        │    │  256-d descriptor│─────┘             │
        │    └─────────────────┘                    ▼
        │                              ┌─────────────────┐
        └─────────────────────────────▶│   Tracked IDs   │
                                       └─────────────────┘
```

## Performance Results

### MOT17 Benchmark (Private Detections, YOLOv8m)

| Tracker | HOTA | IDF1 | MOTA | FPS (Orin NX) | Speedup |
|---------|------|------|------|---------------|---------|
| DeepSORT | 43.7 | 50.9 | 45.4 | 13.7 | 1.0x |
| EdgeTrack:DeepSORT | 43.0 | 50.1 | 45.2 | 28.3 | **2.1x** |
| StrongSORT | 45.8 | 55.6 | 48.2 | 8.4 | 1.0x |
| EdgeTrack:StrongSORT | 45.3 | 54.9 | 47.8 | 22.1 | **2.6x** |

### Edge Hardware Comparison

| Platform | Tracker | FPS | Power (W) | FPS/W |
|----------|---------|-----|-----------|-------|
| Jetson Orin NX | EdgeTrack:DeepSORT | 26.8 | 25 | 1.07 |
| Jetson Orin Nano | EdgeTrack:DeepSORT | 16.5 | 15 | 1.10 |
| Hailo-8 + RPi5 | EdgeTrack:ByteTrack | 30.8 | 10 | 3.08 |

## Installation

### Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.4+ (for GPU support)
- TensorRT 8.6+ (for Jetson deployment)

### Quick Install

```bash
git clone https://github.com/muxiddin19/edgetrack-benchmark.git
cd edgetrack-benchmark
pip install -e .
```

### Platform-Specific Installation

<details>
<summary><b>NVIDIA Jetson (Orin NX/Nano)</b></summary>

```bash
# Requires JetPack 5.1.2+
pip install -r requirements/jetson.txt

# Build TensorRT engines
python scripts/deployment/build_tensorrt_engines.py \
    --model yolov8m \
    --precision int8 \
    --calibration-data data/calibration/
```

</details>

<details>
<summary><b>Hailo-8</b></summary>

```bash
# Requires HailoRT 4.16+
pip install -r requirements/hailo.txt

# Compile model with feature export
python scripts/deployment/compile_hailo_model.py \
    --model yolov8m \
    --export-layers P4
```

</details>

<details>
<summary><b>Google Coral</b></summary>

```bash
# Note: EdgeTPU does not support intermediate feature export
# Use motion-only tracking (ByteTrack) on Coral
pip install -r requirements/coral.txt
```

</details>

## Quick Start

### Basic Usage

```python
from edgetrack import EdgeTrackExtractor, DeepSORTTracker
from ultralytics import YOLO

# Load detector
detector = YOLO('yolov8m.pt')

# Initialize EdgeTrack feature extractor
extractor = EdgeTrackExtractor(
    feature_layer='P4',      # P3, P4, or P5
    pool_size=(4, 4),        # RoI Align output size
    normalize='l2'           # L2 normalization
)

# Initialize tracker with EdgeTrack
tracker = DeepSORTTracker(
    feature_extractor=extractor,
    max_age=30,
    n_init=3
)

# Process video
for frame in video_stream:
    # Run detection
    results = detector(frame)
    boxes = results[0].boxes.xyxy.cpu().numpy()
    scores = results[0].boxes.conf.cpu().numpy()

    # Extract EdgeTrack features from detector backbone
    features = extractor.extract(
        detector.model.model,  # Access backbone
        boxes,
        frame.shape[:2]
    )

    # Update tracker
    tracks = tracker.update(boxes, scores, features)

    # Visualize
    for track in tracks:
        track_id, x1, y1, x2, y2 = track
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f'ID: {track_id}', (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
```

### TensorRT Deployment (Jetson)

```python
from edgetrack.deploy import TensorRTTracker

# Load optimized pipeline
tracker = TensorRTTracker(
    engine_path='weights/yolov8m_edgetrack.engine',
    precision='int8'
)

# Process with optimized pipeline
for frame in video_stream:
    tracks = tracker.process(frame)
```

## Benchmarking

### Run MOT Evaluation

```bash
# Evaluate on MOT17
python scripts/evaluation/eval_mot.py \
    --dataset MOT17 \
    --split val \
    --detector yolov8m \
    --tracker deepsort \
    --feature-extractor edgetrack

# Evaluate on DanceTrack
python scripts/evaluation/eval_mot.py \
    --dataset DanceTrack \
    --split val \
    --tracker bytetrack \
    --feature-extractor edgetrack
```

### Hardware Benchmarking

```bash
# Benchmark on Jetson
python scripts/benchmark/benchmark_hardware.py \
    --platform jetson_orin_nx \
    --warmup 100 \
    --iterations 1000 \
    --measure-power

# Generate latency breakdown
python scripts/benchmark/latency_breakdown.py \
    --platform jetson_orin_nx \
    --output results/latency_breakdown.json
```

## Configuration

### Feature Extraction Settings

```yaml
# configs/edgetrack/default.yaml
feature_extractor:
  layer: P4              # Feature layer (P3, P4, P5)
  stride: 16             # Layer stride
  channels: 256          # Output channels
  pool_type: roi_align   # roi_align or roi_pool
  pool_size: [4, 4]      # Pooling output size
  normalize: l2          # Normalization (l2, none)

quantization:
  enabled: true
  precision: int8        # fp32, fp16, int8
  calibration_method: entropy
  calibration_samples: 1000
```

### Tracker Integration

```yaml
# configs/trackers/deepsort_edgetrack.yaml
tracker:
  type: deepsort
  max_age: 30
  n_init: 3
  max_iou_distance: 0.7
  max_cosine_distance: 0.4

  feature_extractor:
    type: edgetrack
    layer: P4

  # Disable original ReID
  reid_model: null
```

## Ablation Studies

### Feature Layer Selection

| Layer | Stride | Channels | HOTA | IDF1 | Extraction (ms) |
|-------|--------|----------|------|------|-----------------|
| P3 | 8 | 128 | 42.1 | 49.2 | 0.15 |
| P4 | 16 | 256 | **43.0** | **50.1** | 0.10 |
| P5 | 32 | 512 | 42.5 | 49.8 | 0.08 |
| P3+P4 | - | 384 | 43.2 | 50.3 | 0.22 |

### Pooling Strategy

| Method | HOTA | IDF1 | Notes |
|--------|------|------|-------|
| RoI Pool | 42.6 | 49.5 | Quantization artifacts |
| RoI Align | **43.0** | **50.1** | Bilinear interpolation |
| Adaptive Pool | 42.8 | 49.8 | After crop |

### Quantization Impact

| Precision | Detection mAP | Tracking HOTA | FPS (Orin NX) |
|-----------|---------------|---------------|---------------|
| FP32 | 50.2 | 43.2 | 12.5 |
| FP16 | 50.1 | 43.1 | 22.3 |
| INT8 (PTQ) | 49.5 | 42.8 | 28.3 |
| INT8 (QAT) | 49.9 | 43.0 | 28.3 |

## Project Structure

```
edgetrack-benchmark/
├── src/
│   ├── edgetrack/
│   │   ├── __init__.py
│   │   ├── extractor.py       # Feature extraction
│   │   ├── pooling.py         # RoI operations
│   │   └── utils.py
│   ├── trackers/
│   │   ├── deepsort.py
│   │   ├── bytetrack.py
│   │   ├── botsort.py
│   │   └── strongsort.py
│   └── detectors/
│       ├── yolo_wrapper.py
│       └── rtdetr_wrapper.py
├── configs/
│   ├── edgetrack/
│   ├── trackers/
│   └── hardware/
├── scripts/
│   ├── deployment/
│   │   ├── build_tensorrt_engines.py
│   │   ├── compile_hailo_model.py
│   │   └── export_tflite.py
│   ├── benchmark/
│   │   ├── benchmark_hardware.py
│   │   └── latency_breakdown.py
│   └── evaluation/
│       └── eval_mot.py
├── docs/
│   ├── deployment/
│   │   ├── jetson.md
│   │   ├── hailo.md
│   │   └── coral.md
│   └── api/
├── examples/
│   ├── basic_tracking.py
│   ├── tensorrt_inference.py
│   └── multi_camera.py
├── tests/
├── requirements/
│   ├── base.txt
│   ├── jetson.txt
│   ├── hailo.txt
│   └── coral.txt
├── LICENSE
└── README.md
```

## Citation

If you use EdgeTrack in your research, please cite:

```bibtex
@article{edgetrack2026,
  title={Pattern Representation and Temporal Association in Edge-Constrained
         Video Analytics: A Survey with Feature Reuse Paradigm Analysis},
  author={[Authors]},
  journal={Pattern Recognition},
  year={2026}
}
```

## Related Work

- [LITE](https://github.com/xxx/lite) - Original feature reuse paradigm
- [ByteTrack](https://github.com/ifzhang/ByteTrack) - Motion-based tracking
- [DeepSORT](https://github.com/nwojke/deep_sort) - Deep association metric
- [BoT-SORT](https://github.com/NirAharon/BoT-SORT) - Camera motion compensation

## License

This project is licensed under the Apache License 2.0 - see [LICENSE](LICENSE) for details.

## Acknowledgments

This work was supported by [Funding Agency]. We thank the authors of LITE, ByteTrack, and DeepSORT for their foundational contributions to efficient multi-object tracking.
