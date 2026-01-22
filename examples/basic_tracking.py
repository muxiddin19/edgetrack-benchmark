#!/usr/bin/env python3
"""
Basic EdgeTrack Example

Demonstrates how to use EdgeTrack for efficient multi-object tracking
by reusing detector features instead of a dedicated ReID network.

Usage:
    python examples/basic_tracking.py --video input.mp4 --output output.mp4
"""

import argparse
import cv2
import numpy as np
from pathlib import Path

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ultralytics import YOLO
from edgetrack import EdgeTrackExtractor
from trackers import DeepSORTTracker


def parse_args():
    parser = argparse.ArgumentParser(description="EdgeTrack Demo")
    parser.add_argument("--video", type=str, required=True, help="Input video")
    parser.add_argument("--output", type=str, help="Output video")
    parser.add_argument("--model", type=str, default="yolov8m.pt", help="YOLO model")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--show", action="store_true", help="Display output")
    return parser.parse_args()


def draw_tracks(frame, tracks, colors=None):
    """Draw tracking results on frame."""
    if colors is None:
        np.random.seed(42)
        colors = np.random.randint(0, 255, (1000, 3)).tolist()

    for track in tracks:
        track_id = int(track[0])
        x1, y1, x2, y2 = map(int, track[1:5])

        color = colors[track_id % len(colors)]

        # Draw box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Draw ID label
        label = f"ID: {track_id}"
        (label_w, label_h), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1
        )
        cv2.rectangle(
            frame,
            (x1, y1 - label_h - 10),
            (x1 + label_w, y1),
            color,
            -1,
        )
        cv2.putText(
            frame,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
        )

    return frame


def main():
    args = parse_args()

    # Load detector
    print(f"Loading detector: {args.model}")
    detector = YOLO(args.model)

    # Initialize EdgeTrack feature extractor
    extractor = EdgeTrackExtractor(
        feature_layer='P4',
        pool_size=(4, 4),
        normalize='l2',
    )

    # Initialize tracker
    tracker = DeepSORTTracker(
        max_age=30,
        n_init=3,
        max_cosine_distance=0.4,
    )

    # Open video
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Error: Cannot open video {args.video}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Setup output video
    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    frame_count = 0
    total_time = 0

    print("Processing video...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Run detection
        import time
        start = time.time()

        results = detector(frame, conf=args.conf, verbose=False)

        # Extract boxes and scores
        boxes = results[0].boxes.xyxy.cpu().numpy()
        scores = results[0].boxes.conf.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()

        # Filter for persons only (class 0)
        person_mask = classes == 0
        boxes = boxes[person_mask]
        scores = scores[person_mask]

        # Extract EdgeTrack features
        if len(boxes) > 0:
            # Get feature map from detector backbone
            # Note: This is a simplified example. In practice, you would
            # hook into the detector's forward pass to get intermediate features.
            import torch
            with torch.no_grad():
                img_tensor = torch.from_numpy(frame).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                img_tensor = img_tensor.to(next(detector.model.parameters()).device)

                # Run backbone
                backbone = detector.model.model.model[:10]  # Up to P4
                feat_map = backbone(img_tensor)

                # Extract features
                features = extractor.extract(feat_map, boxes, (height, width))
                features = features.cpu().numpy()
        else:
            features = np.zeros((0, 256))

        # Update tracker
        tracks = tracker.update(boxes, scores, features)

        elapsed = time.time() - start
        total_time += elapsed

        # Draw results
        frame = draw_tracks(frame, tracks)

        # Add FPS counter
        current_fps = 1.0 / elapsed if elapsed > 0 else 0
        cv2.putText(
            frame,
            f"FPS: {current_fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"Tracks: {len(tracks)}",
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

        # Write or display
        if writer:
            writer.write(frame)

        if args.show:
            cv2.imshow("EdgeTrack Demo", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        if frame_count % 100 == 0:
            avg_fps = frame_count / total_time
            print(f"Frame {frame_count} - Average FPS: {avg_fps:.1f}")

    # Cleanup
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # Print summary
    avg_fps = frame_count / total_time if total_time > 0 else 0
    print(f"\nProcessing complete!")
    print(f"  Frames: {frame_count}")
    print(f"  Average FPS: {avg_fps:.1f}")
    if args.output:
        print(f"  Output saved to: {args.output}")


if __name__ == "__main__":
    main()
