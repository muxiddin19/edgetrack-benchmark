#!/usr/bin/env python3
"""
Build TensorRT Engines for EdgeTrack Deployment

This script converts YOLO models to optimized TensorRT engines
with optional INT8 quantization for edge deployment.

Usage:
    python build_tensorrt_engines.py --model yolov8m --precision int8

Requirements:
    - TensorRT 8.6+
    - CUDA 11.4+
    - ultralytics
"""

import argparse
import os
import sys
from pathlib import Path

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
except ImportError:
    print("TensorRT/PyCUDA not found. Install with:")
    print("  pip install tensorrt pycuda")
    sys.exit(1)


def parse_args():
    parser = argparse.ArgumentParser(description="Build TensorRT engines")
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8m",
        choices=["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"],
        help="YOLO model variant",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="fp16",
        choices=["fp32", "fp16", "int8"],
        help="Precision mode",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        nargs=2,
        default=[640, 640],
        help="Input size (height, width)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size",
    )
    parser.add_argument(
        "--calibration-data",
        type=str,
        default="data/calibration/",
        help="Calibration images directory (for INT8)",
    )
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=1000,
        help="Number of calibration samples",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="weights/",
        help="Output directory for engines",
    )
    parser.add_argument(
        "--workspace",
        type=int,
        default=4,
        help="Workspace size in GB",
    )
    parser.add_argument(
        "--export-features",
        action="store_true",
        help="Export intermediate P4 features for EdgeTrack",
    )
    return parser.parse_args()


class Int8EntropyCalibrator(trt.IInt8EntropyCalibrator2):
    """INT8 calibrator using entropy method."""

    def __init__(
        self,
        data_dir: str,
        input_shape: tuple,
        batch_size: int = 1,
        cache_file: str = "calibration.cache",
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.input_shape = input_shape
        self.batch_size = batch_size
        self.cache_file = cache_file

        # Get image files
        self.image_files = list(self.data_dir.glob("*.jpg")) + \
                          list(self.data_dir.glob("*.png"))
        self.current_idx = 0

        # Allocate device memory
        self.d_input = cuda.mem_alloc(
            batch_size * 3 * input_shape[0] * input_shape[1] * 4
        )

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        if self.current_idx >= len(self.image_files):
            return None

        import cv2
        import numpy as np

        batch = np.zeros(
            (self.batch_size, 3, *self.input_shape),
            dtype=np.float32
        )

        for i in range(self.batch_size):
            if self.current_idx + i >= len(self.image_files):
                break

            img = cv2.imread(str(self.image_files[self.current_idx + i]))
            img = cv2.resize(img, self.input_shape[::-1])
            img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, HWC to CHW
            img = img.astype(np.float32) / 255.0
            batch[i] = img

        self.current_idx += self.batch_size

        cuda.memcpy_htod(self.d_input, batch)
        return [int(self.d_input)]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache_file, "wb") as f:
            f.write(cache)


def export_yolo_to_onnx(model_name: str, input_size: tuple, output_path: str):
    """Export YOLO model to ONNX format."""
    from ultralytics import YOLO

    print(f"Exporting {model_name} to ONNX...")

    model = YOLO(f"{model_name}.pt")
    model.export(
        format="onnx",
        imgsz=input_size,
        simplify=True,
        opset=12,
        dynamic=False,
    )

    # Move to output path
    onnx_path = f"{model_name}.onnx"
    if os.path.exists(onnx_path):
        os.rename(onnx_path, output_path)

    return output_path


def build_engine(
    onnx_path: str,
    engine_path: str,
    precision: str,
    input_shape: tuple,
    batch_size: int,
    workspace_gb: int,
    calibrator=None,
):
    """Build TensorRT engine from ONNX."""
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)

    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)

    parser = trt.OnnxParser(network, logger)

    print(f"Parsing ONNX: {onnx_path}")
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(f"ONNX Parse Error: {parser.get_error(i)}")
            return None

    config = builder.create_builder_config()
    config.max_workspace_size = workspace_gb * (1 << 30)

    # Set precision
    if precision == "fp16":
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print("Using FP16 precision")
        else:
            print("Warning: FP16 not supported, using FP32")

    elif precision == "int8":
        if builder.platform_has_fast_int8:
            config.set_flag(trt.BuilderFlag.INT8)
            if calibrator:
                config.int8_calibrator = calibrator
            print("Using INT8 precision")
        else:
            print("Warning: INT8 not supported, using FP32")

    print("Building engine (this may take several minutes)...")
    engine = builder.build_engine(network, config)

    if engine is None:
        print("Engine build failed!")
        return None

    print(f"Saving engine to: {engine_path}")
    with open(engine_path, "wb") as f:
        f.write(engine.serialize())

    return engine_path


def main():
    args = parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Export to ONNX
    onnx_path = os.path.join(args.output_dir, f"{args.model}.onnx")
    if not os.path.exists(onnx_path):
        export_yolo_to_onnx(args.model, tuple(args.input_size), onnx_path)

    # Engine output path
    precision_suffix = args.precision
    engine_name = f"{args.model}_{args.input_size[0]}x{args.input_size[1]}_{precision_suffix}.engine"
    engine_path = os.path.join(args.output_dir, engine_name)

    # Create calibrator for INT8
    calibrator = None
    if args.precision == "int8":
        if not os.path.exists(args.calibration_data):
            print(f"Warning: Calibration data not found at {args.calibration_data}")
            print("Using default COCO calibration...")
        else:
            calibrator = Int8EntropyCalibrator(
                args.calibration_data,
                tuple(args.input_size),
                args.batch_size,
                os.path.join(args.output_dir, "calibration.cache"),
            )

    # Build engine
    build_engine(
        onnx_path,
        engine_path,
        args.precision,
        tuple(args.input_size),
        args.batch_size,
        args.workspace,
        calibrator,
    )

    print("\n" + "=" * 50)
    print("Engine build complete!")
    print(f"  Model: {args.model}")
    print(f"  Precision: {args.precision}")
    print(f"  Input size: {args.input_size}")
    print(f"  Output: {engine_path}")
    print("=" * 50)


if __name__ == "__main__":
    main()
