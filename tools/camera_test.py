#!/usr/bin/env python3
"""
Camera connection test utility.
Usage:
    python tools/camera_test.py --camera 0
"""

import argparse
import sys
import time

try:
    import cv2
except Exception:
    print(
        "Error: OpenCV is required. Install with `pip install opencv-contrib-python`."
    )
    raise


def main():
    parser = argparse.ArgumentParser(description="Camera connection test")
    parser.add_argument(
        "--camera", type=int, default=0, help="Camera index (default: 0)"
    )
    parser.add_argument("--width", type=int, default=None, help="Requested frame width")
    parser.add_argument(
        "--height", type=int, default=None, help="Requested frame height"
    )
    parser.add_argument(
        "--no-display", action="store_true", help="Headless mode (do not open window)"
    )
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Error: cannot open camera {args.camera}")
        return 2

    if args.width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps_str = f"{fps:.2f}" if fps and fps > 0 else "unknown"

    print(f"Camera {args.camera} opened. Resolution: {width}x{height}, FPS: {fps_str}")
    frame_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: failed to read frame")
                break
            frame_count += 1
            if not args.no_display:
                cv2.imshow("camera_test", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    print("Exit key pressed.")
                    break
            else:
                if frame_count % 30 == 0:
                    print(f"Read {frame_count} frames...")
            # small sleep to let CPU breathe
            time.sleep(0.001)
    finally:
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    print("Camera test finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
