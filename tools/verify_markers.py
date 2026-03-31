#!/usr/bin/env python3
"""
Verify arUco detection on generated marker images using multiple preprocessors.

Usage:
  python tools/verify_markers.py --dir test/assets --dict DICT_4X4_50
"""

import argparse
import os
import sys
from typing import List, Tuple

import cv2
import numpy as np
from cv2 import aruco

PREPROCESSORS = []


def prep_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def prep_otsu(img: np.ndarray) -> np.ndarray:
    gray = prep_gray(img)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


def prep_otsu_inv(img: np.ndarray) -> np.ndarray:
    return 255 - prep_otsu(img)


def prep_adapt_mean(img: np.ndarray) -> np.ndarray:
    g = prep_gray(img)
    return cv2.adaptiveThreshold(
        g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2
    )


def prep_adapt_gauss(img: np.ndarray) -> np.ndarray:
    g = prep_gray(img)
    return cv2.adaptiveThreshold(
        g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )


def prep_thresh127(img: np.ndarray) -> np.ndarray:
    g = prep_gray(img)
    _, t = cv2.threshold(g, 127, 255, cv2.THRESH_BINARY)
    return t


PREPROCESSORS = [
    ("gray", prep_gray),
    ("otsu", prep_otsu),
    ("otsu_inv", prep_otsu_inv),
    ("adapt_mean", prep_adapt_mean),
    ("adapt_gauss", prep_adapt_gauss),
    ("th127", prep_thresh127),
]


def detect_markers(img: np.ndarray, ar_dict) -> Tuple[List[int], object]:
    params = None
    try:
        params = aruco.DetectorParameters_create()
    except Exception:
        params = None
    try:
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if params is not None:
            corners, ids, _ = aruco.detectMarkers(gray, ar_dict, parameters=params)
        else:
            corners, ids, _ = aruco.detectMarkers(gray, ar_dict)
        if ids is None:
            return [], corners
        return [int(x) for x in ids.flatten()], corners
    except Exception:
        return [], None


def try_preprocessors(img_path: str, ar_dict) -> Tuple[str, List[int]]:
    img = cv2.imread(img_path)
    if img is None:
        return ("load_fail", [])

    # try a few scales as well
    scales = [1.0, 0.5, 2.0]
    for scale in scales:
        if scale != 1.0:
            h, w = img.shape[:2]
            img_s = cv2.resize(
                img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_NEAREST
            )
        else:
            img_s = img

        for name, func in PREPROCESSORS:
            try:
                proc = func(img_s)
            except Exception:
                continue
            ids, corners = detect_markers(proc, ar_dict)
            if ids:
                return (f"scale={scale};pre={name}", ids)
    return ("none", [])


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--dir", default="test/assets", help="Directory with generated images"
    )
    p.add_argument("--dict", default="DICT_4X4_50", help="arUco dictionary name")
    args = p.parse_args()

    dict_map = {
        "DICT_4X4_50": aruco.DICT_4X4_50,
        "DICT_4X4_100": aruco.DICT_4X4_100,
        "DICT_5X5_100": aruco.DICT_5X5_100,
        "DICT_6X6_250": aruco.DICT_6X6_250,
        "DICT_7X7_1000": aruco.DICT_7X7_1000,
        "DICT_ARUCO_ORIGINAL": aruco.DICT_ARUCO_ORIGINAL,
    }

    if args.dict not in dict_map:
        print("Unknown dict", args.dict)
        return 2
    try:
        ar_dict = aruco.getPredefinedDictionary(dict_map[args.dict])
    except Exception:
        ar_dict = aruco.Dictionary_get(dict_map[args.dict])

    files = [
        os.path.join(args.dir, f)
        for f in os.listdir(args.dir)
        if f.lower().endswith(".png")
    ]
    if not files:
        print("No PNG files in", args.dir)
        return 1

    for f in sorted(files):
        mode, ids = try_preprocessors(f, ar_dict)
        print(f"{os.path.basename(f)} -> mode={mode} ids={ids}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
