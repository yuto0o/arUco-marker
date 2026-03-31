"""
Simple arUco detector wrapper using OpenCV.
"""

import cv2

DEFAULT_DICT = "DICT_4X4_50"

_DICT_NAME_TO_ID = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
    "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
    "DICT_7X7_1000": cv2.aruco.DICT_7X7_1000,
    "DICT_ARUCO_ORIGINAL": cv2.aruco.DICT_ARUCO_ORIGINAL,
}


class ArucoDetector:
    def __init__(self, dict_name: str = DEFAULT_DICT):
        dict_id = _DICT_NAME_TO_ID.get(dict_name, cv2.aruco.DICT_4X4_50)
        # Create dictionary (support different OpenCV versions)
        try:
            self.aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
        except Exception:
            self.aruco_dict = cv2.aruco.Dictionary_get(dict_id)

        # Detector parameters: prefer DetectorParameters_create, fallback if needed
        try:
            self.parameters = cv2.aruco.DetectorParameters_create()
        except Exception:
            try:
                # some builds expose a class-like constructor
                self.parameters = cv2.aruco.DetectorParameters()
            except Exception:
                self.parameters = None

        # Try to use the newer ArucoDetector object when available
        self.detector = None
        if hasattr(cv2.aruco, "ArucoDetector"):
            try:
                self.detector = cv2.aruco.ArucoDetector(
                    self.aruco_dict, self.parameters
                )
            except Exception:
                self.detector = None

    def detect(self, frame):
        """Detect markers. Returns (corners, ids, rejected) where ids is None or array."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Prefer using the ArucoDetector object if available, otherwise fall back
        # to cv2.aruco.detectMarkers with parameters when possible.
        if getattr(self, "detector", None) is not None:
            try:
                corners, ids, rejected = self.detector.detectMarkers(gray)
                return corners, ids, rejected
            except Exception:
                pass

        # fallback
        if self.parameters is not None:
            try:
                corners, ids, rejected = cv2.aruco.detectMarkers(
                    gray, self.aruco_dict, parameters=self.parameters
                )
                return corners, ids, rejected
            except Exception:
                pass

        # last-resort call without parameters
        try:
            corners, ids, rejected = cv2.aruco.detectMarkers(gray, self.aruco_dict)
            return corners, ids, rejected
        except Exception:
            return [], None, None

    def draw(self, frame, corners, ids):
        if ids is None or len(ids) == 0:
            return frame
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        return frame


# """
# Simple arUco detector wrapper using OpenCV (requires opencv-contrib-python).
# """

# import cv2

# DEFAULT_DICT = "DICT_4X4_50"

# _DICT_NAME_TO_ID = {
#     "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
#     "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
#     "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
#     "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
#     "DICT_ARUCO_ORIGINAL": cv2.aruco.DICT_ARUCO_ORIGINAL,
# }


# class ArucoDetector:
#     def __init__(self, dict_name: str = DEFAULT_DICT):
#         dict_id = _DICT_NAME_TO_ID.get(dict_name, cv2.aruco.DICT_4X4_50)
#         try:
#             # modern API
#             self.aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
#             self.parameters = cv2.aruco.DetectorParameters_create()
#             self._use_detector = False
#         except AttributeError:
#             # fallback / older OpenCV
#             self.aruco_dict = cv2.aruco.Dictionary_get(dict_id)
#             self.parameters = cv2.aruco.DetectorParameters_create()
#         # Some OpenCV versions provide a Detector object
#         if hasattr(cv2.aruco, "ArucoDetector"):
#             try:
#                 self.detector = cv2.aruco.ArucoDetector(
#                     self.aruco_dict, self.parameters
#                 )
#                 self._use_detector = True
#             except Exception:
#                 self.detector = None

#     def detect(self, frame):
#         """Detect markers. Returns (corners, ids, rejected) where ids is None or array."""
#         gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#         detector = getattr(self, "detector", None)
#         if getattr(self, "_use_detector", False) and detector is not None:
#             corners, ids, rejected = detector.detectMarkers(gray)
#         else:
#             corners, ids, rejected = cv2.aruco.detectMarkers(
#                 gray, self.aruco_dict, parameters=self.parameters
#             )
#         return corners, ids, rejected

#     def draw(self, frame, corners, ids):
#         if ids is None or len(ids) == 0:
#             return frame
#         cv2.aruco.drawDetectedMarkers(frame, corners, ids)
#         return frame
