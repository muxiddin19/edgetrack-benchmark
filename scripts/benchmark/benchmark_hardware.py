#!/usr/bin/env python3
"""
Hardware Benchmarking Script for EdgeTrack

Measures FPS, latency, power consumption, and memory usage
across different edge hardware platforms.

Usage:
    python benchmark_hardware.py --platform jetson_orin_nx --iterations 1000
"""

import argparse
import time
import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, List
import subprocess
import threading


@dataclass
class BenchmarkResult:
    """Container for benchmark results."""
    platform: str
    model: str
    precision: str
    input_size: tuple

    # Timing
    fps_mean: float
    fps_std: float
    latency_mean_ms: float
    latency_std_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float

    # Power
    power_mean_w: Optional[float] = None
    power_std_w: Optional[float] = None
    fps_per_watt: Optional[float] = None
    energy_per_frame_mj: Optional[float] = None

    # Memory
    gpu_memory_mb: Optional[float] = None
    cpu_memory_mb: Optional[float] = None

    # Breakdown
    preprocess_ms: Optional[float] = None
    inference_ms: Optional[float] = None
    postprocess_ms: Optional[float] = None
    tracking_ms: Optional[float] = None


class PowerMonitor:
    """Monitor power consumption on Jetson devices."""

    def __init__(self, platform: str):
        self.platform = platform
        self.readings = []
        self._running = False
        self._thread = None

    def start(self):
        """Start power monitoring in background thread."""
        self._running = True
        self._thread = threading.Thread(target=self._monitor_loop)
        self._thread.start()

    def stop(self) -> List[float]:
        """Stop monitoring and return readings."""
        self._running = False
        if self._thread:
            self._thread.join()
        return self.readings

    def _monitor_loop(self):
        """Background monitoring loop."""
        while self._running:
            power = self._read_power()
            if power is not None:
                self.readings.append(power)
            time.sleep(0.1)  # 10 Hz sampling

    def _read_power(self) -> Optional[float]:
        """Read current power consumption."""
        if "jetson" in self.platform.lower():
            return self._read_jetson_power()
        elif "hailo" in self.platform.lower():
            return self._read_hailo_power()
        return None

    def _read_jetson_power(self) -> Optional[float]:
        """Read power from Jetson INA3221 sensor."""
        try:
            # Read from sysfs
            power_paths = [
                "/sys/bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon*/power1_input",
                "/sys/devices/c250000.i2c/i2c-7/7-0040/hwmon/hwmon*/power1_input",
            ]

            import glob
            for pattern in power_paths:
                paths = glob.glob(pattern)
                if paths:
                    with open(paths[0]) as f:
                        # Value in microwatts
                        return float(f.read().strip()) / 1_000_000

            # Fallback to tegrastats parsing
            result = subprocess.run(
                ["tegrastats", "--interval", "100", "--logfile", "/tmp/power.log"],
                timeout=0.2,
                capture_output=True,
            )
            return None

        except Exception:
            return None

    def _read_hailo_power(self) -> Optional[float]:
        """Read power from Hailo-8 device."""
        try:
            result = subprocess.run(
                ["hailortcli", "measure-power"],
                capture_output=True,
                text=True,
                timeout=1,
            )
            # Parse output for power value
            for line in result.stdout.split("\n"):
                if "power" in line.lower():
                    parts = line.split()
                    for i, p in enumerate(parts):
                        if p.lower() == "power":
                            return float(parts[i + 1])
            return None
        except Exception:
            return None


def benchmark_inference(
    model_path: str,
    input_size: tuple,
    warmup: int = 100,
    iterations: int = 1000,
    measure_power: bool = False,
    platform: str = "unknown",
) -> BenchmarkResult:
    """
    Run inference benchmark.

    Args:
        model_path: Path to model (TensorRT engine, ONNX, or PyTorch)
        input_size: Input size (height, width)
        warmup: Warmup iterations
        iterations: Benchmark iterations
        measure_power: Whether to measure power consumption
        platform: Platform name for power monitoring

    Returns:
        BenchmarkResult with timing statistics
    """
    import torch

    # Determine model type and load
    if model_path.endswith(".engine"):
        from edgetrack.deploy import TensorRTInference
        model = TensorRTInference(model_path)
        run_fn = model.infer
    elif model_path.endswith(".onnx"):
        import onnxruntime as ort
        sess = ort.InferenceSession(model_path)
        input_name = sess.get_inputs()[0].name
        run_fn = lambda x: sess.run(None, {input_name: x})
    else:
        from ultralytics import YOLO
        model = YOLO(model_path)
        run_fn = lambda x: model(x, verbose=False)

    # Create dummy input
    dummy_input = np.random.randn(1, 3, *input_size).astype(np.float32)

    # Warmup
    print(f"Warming up ({warmup} iterations)...")
    for _ in range(warmup):
        _ = run_fn(dummy_input)

    # Synchronize GPU
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # Start power monitoring
    power_monitor = None
    if measure_power:
        power_monitor = PowerMonitor(platform)
        power_monitor.start()

    # Benchmark
    print(f"Benchmarking ({iterations} iterations)...")
    latencies = []

    for i in range(iterations):
        start = time.perf_counter()
        _ = run_fn(dummy_input)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        latency = (time.perf_counter() - start) * 1000  # ms
        latencies.append(latency)

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{iterations} - Current FPS: {1000 / np.mean(latencies[-100:]):.1f}")

    # Stop power monitoring
    power_readings = []
    if power_monitor:
        power_readings = power_monitor.stop()

    # Compute statistics
    latencies = np.array(latencies)
    fps = 1000 / latencies

    result = BenchmarkResult(
        platform=platform,
        model=Path(model_path).stem,
        precision="auto",
        input_size=input_size,
        fps_mean=float(np.mean(fps)),
        fps_std=float(np.std(fps)),
        latency_mean_ms=float(np.mean(latencies)),
        latency_std_ms=float(np.std(latencies)),
        latency_p50_ms=float(np.percentile(latencies, 50)),
        latency_p95_ms=float(np.percentile(latencies, 95)),
        latency_p99_ms=float(np.percentile(latencies, 99)),
    )

    # Add power metrics
    if power_readings:
        power_arr = np.array(power_readings)
        result.power_mean_w = float(np.mean(power_arr))
        result.power_std_w = float(np.std(power_arr))
        result.fps_per_watt = result.fps_mean / result.power_mean_w
        result.energy_per_frame_mj = (result.power_mean_w / result.fps_mean) * 1000

    return result


def print_results(result: BenchmarkResult):
    """Pretty print benchmark results."""
    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)
    print(f"Platform: {result.platform}")
    print(f"Model: {result.model}")
    print(f"Input size: {result.input_size}")
    print("-" * 60)
    print(f"FPS: {result.fps_mean:.1f} +/- {result.fps_std:.1f}")
    print(f"Latency (mean): {result.latency_mean_ms:.2f} ms")
    print(f"Latency (p50): {result.latency_p50_ms:.2f} ms")
    print(f"Latency (p95): {result.latency_p95_ms:.2f} ms")
    print(f"Latency (p99): {result.latency_p99_ms:.2f} ms")

    if result.power_mean_w:
        print("-" * 60)
        print(f"Power: {result.power_mean_w:.1f} +/- {result.power_std_w:.1f} W")
        print(f"FPS/W: {result.fps_per_watt:.2f}")
        print(f"Energy/frame: {result.energy_per_frame_mj:.2f} mJ")

    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Hardware benchmark")
    parser.add_argument("--model", type=str, required=True, help="Model path")
    parser.add_argument("--platform", type=str, default="unknown", help="Platform name")
    parser.add_argument("--input-size", type=int, nargs=2, default=[640, 640])
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--measure-power", action="store_true")
    parser.add_argument("--output", type=str, help="Output JSON file")

    args = parser.parse_args()

    result = benchmark_inference(
        args.model,
        tuple(args.input_size),
        args.warmup,
        args.iterations,
        args.measure_power,
        args.platform,
    )

    print_results(result)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(asdict(result), f, indent=2)
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
