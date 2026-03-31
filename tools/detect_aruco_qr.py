#!/usr/bin/env python3
"""
Live detection demo: arUco (primary) and QR (secondary).
Usage:
  uv  run python -m tools.detect_aruco_qr --camera=1
"""

import argparse
import os
import sys
import time

import cv2

from qrcode.detectors.aruco_detector import ArucoDetector
from qrcode.detectors.qr_detector import QRDetector

# Ensure repository root is on sys.path before importing local package
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def draw_text(frame, text, pos=(10, 30), color=(0, 255, 0)):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def main():
    parser = argparse.ArgumentParser(description="Detect arUco and QR in live camera")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--no-display", action="store_true", help="Headless mode")
    parser.add_argument(
        "--dict", type=str, default="DICT_7X7_1000", help="arUco dictionary name"
    )
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Error: cannot open camera {args.camera}")
        return 2

    ar = ArucoDetector(dict_name=args.dict)
    qr = QRDetector()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from camera")
                break

            corners, ids, _ = ar.detect(frame)
            if ids is not None and len(ids) > 0:
                ar.draw(frame, corners, ids)
                try:
                    ids_list = [int(x) for x in ids.flatten()]
                except Exception:
                    ids_list = ids.tolist() if hasattr(ids, "tolist") else str(ids)
                draw_text(frame, f"aruco IDs: {ids_list}", (10, 30))
                print("Detected arUco IDs:", ids_list)

            data, points = qr.detect_and_decode(frame)
            if data:
                if points is not None:
                    try:
                        pts = points.astype(int).reshape(-1, 2)
                        for i in range(len(pts)):
                            cv2.line(
                                frame,
                                tuple(pts[i]),
                                tuple(pts[(i + 1) % len(pts)]),
                                (255, 0, 0),
                                2,
                            )
                    except Exception:
                        pass
                draw_text(frame, f"QR: {data}", (10, 60), color=(255, 0, 0))
                print("Decoded QR:", data)

            if not args.no_display:
                cv2.imshow("detect_aruco_qr", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    print("Exit key pressed.")
                    break
            else:
                time.sleep(0.01)
    finally:
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
