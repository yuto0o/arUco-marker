"""
Simple QR code detector wrapper using OpenCV's QRCodeDetector.
"""

from typing import Any, Optional, Tuple

import cv2


class QRDetector:
    def __init__(self):
        self.detector = cv2.QRCodeDetector()

    def detect_and_decode(self, frame) -> Tuple[Optional[str], Optional[Any]]:
        """
        Returns (data, points)
        - data: decoded string or None if not decoded
        - points: corner points of QR code or None
        """
        data, points, straight_qrcode = self.detector.detectAndDecode(frame)
        if data == "":
            return None, points
        return data, points
