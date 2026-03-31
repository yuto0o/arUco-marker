python のacrcoコードを差し替えたい

==================
もともとは
#!/usr/bin/env python3
"""
Generate arUco marker images.

Usage examples:
  python tools/generate_aruco.py --ids 0 1 2 --output-dir test/assets --size 512 --label
  python tools/generate_aruco.py --range 0 9 --dict DICT_5X5_100
"""

import argparse
import os
import sys
import traceback

import cv2
import numpy as np

_DICT_NAME_TO_ID = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
    "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
    "DICT_7X7_1000": cv2.aruco.DICT_7X7_1000,
    "DICT_ARUCO_ORIGINAL": cv2.aruco.DICT_ARUCO_ORIGINAL,
}


def get_dictionary(dict_name):
    dict_id = _DICT_NAME_TO_ID.get(dict_name)
    if dict_id is None:
        raise ValueError(f"Unknown arUco dictionary: {dict_name}")
    try:
        ar_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    except AttributeError:
        ar_dict = cv2.aruco.Dictionary_get(dict_id)
    return ar_dict, dict_id


def make_marker(aruco_dict, dict_id, mid, size):
    """Create a single-channel arUco marker image of pixel dimensions `size` x `size`.

    Strategy:
    - Prefer OpenCV's module-level `drawMarker` using a predefined dictionary
      constructed from `dict_id` (ensures we use the OpenCV-provided object).
    - Fall back to the dictionary instance `drawMarker` if present.
    - Finally, reconstruct from `bytesList` when necessary.
    """

    print(
        f"make_marker: entry dict_id={dict_id} mid={mid} size={size} aruco_dict_type={type(aruco_dict)}"
    )
    # Try module-level drawMarker using a predefined dict constructed from dict_id
    try:
        draw_mod = getattr(cv2.aruco, "drawMarker", None)
        print("make_marker: draw_mod exists=", bool(draw_mod), "type=", type(draw_mod))
        if draw_mod is not None:
            try:
                try:
                    predef = cv2.aruco.getPredefinedDictionary(dict_id)
                except Exception:
                    print(
                        f"make_marker: getPredefinedDictionary failed for dict_id={dict_id}, fallback to provided aruco_dict"
                    )
                    predef = aruco_dict
                print("make_marker: calling draw_mod(predef, mid, size)")
                marker = draw_mod(predef, int(mid), int(size))
                print(
                    "make_marker: draw_mod returned",
                    getattr(marker, "shape", None),
                    getattr(marker, "dtype", None),
                )
                if marker is not None and getattr(marker, "ndim", 2) >= 2:
                    print(f"make_marker: used draw_mod for id={mid}")
                    return marker
            except Exception:
                print(
                    f"make_marker: draw_mod failed for id={mid}, error:\n{traceback.format_exc()}"
                )
                marker = np.zeros((size, size), dtype=np.uint8)
                try:
                    draw_mod(predef, int(mid), int(size), marker)
                    print(f"make_marker: used draw_mod(buffer) for id={mid}")
                    return marker
                except Exception:
                    print(
                        f"make_marker: draw_mod(buffer) also failed for id={mid}, error:\n{traceback.format_exc()}"
                    )
                    pass
    except Exception:
        pass

    # Try instance-level drawMarker on the provided dictionary object
    try:
        draw_inst = getattr(aruco_dict, "drawMarker", None)
        print(
            "make_marker: draw_inst exists=", bool(draw_inst), "type=", type(draw_inst)
        )
        if draw_inst is not None:
            try:
                print("make_marker: calling draw_inst(mid, size)")
                marker = draw_inst(int(mid), int(size))
                print(
                    "make_marker: draw_inst returned",
                    getattr(marker, "shape", None),
                    getattr(marker, "dtype", None),
                )
                if marker is not None and getattr(marker, "ndim", 2) >= 2:
                    print(f"make_marker: used draw_inst for id={mid}")
                    return marker
            except Exception:
                print(
                    f"make_marker: draw_inst failed for id={mid}, error:\n{traceback.format_exc()}"
                )
                marker = np.zeros((size, size), dtype=np.uint8)
                try:
                    draw_inst(int(mid), int(size), marker)
                    print(f"make_marker: used draw_inst(buffer) for id={mid}")
                    return marker
                except Exception:
                    print(
                        f"make_marker: draw_inst(buffer) also failed for id={mid}, error:\n{traceback.format_exc()}"
                    )
                    pass
    except Exception:
        pass

    # Fallback: reconstruct from bytesList if available
    bytes_list = getattr(aruco_dict, "bytesList", None)
    if bytes_list is None:
        bytes_list = getattr(aruco_dict, "bytes_list", None)
    if bytes_list is not None:
        try:
            b = np.asarray(bytes_list[int(mid)])
            b_flat = b.ravel().astype(np.uint8)
            bits = np.unpackbits(b_flat, bitorder="big")
            marker_size = getattr(aruco_dict, "markerSize", None) or getattr(
                aruco_dict, "marker_size", None
            )
            if marker_size is None:
                marker_size = int(np.sqrt(bits.size))
            bits = bits[: marker_size * marker_size]
            grid = bits.reshape((marker_size, marker_size)).astype(np.uint8)
            # map to pixel values: 1 -> black(0), 0 -> white(255)
            cell = (1 - grid) * 255
            # add 1-cell black border around the grid to match OpenCV drawMarker
            bordered = np.pad(cell, pad_width=1, mode="constant", constant_values=0)
            # scale to requested size with nearest neighbor to preserve crisp edges
            img = cv2.resize(
                bordered, (int(size), int(size)), interpolation=cv2.INTER_NEAREST
            )
            # ensure outermost border is black; if it's inverted, flip
            try:
                h, w = img.shape[:2]
                sample = max(1, int(min(h, w) * 0.02))
                border_vals = np.concatenate(
                    [
                        img[:sample, :].ravel(),
                        img[-sample:, :].ravel(),
                        img[:, :sample].ravel(),
                        img[:, -sample:].ravel(),
                    ]
                )
                if border_vals.mean() > 127:
                    img = 255 - img
            except Exception:
                pass
            print(f"make_marker: used bytesList reconstruction for id={mid}")
            return img
        except Exception:
            pass

    raise RuntimeError(
        "No method to draw marker (drawMarker or bytesList). Install opencv-contrib-python."
    )


def save_marker(marker, out_path, label=None):
    # marker is single-channel; ensure grayscale
    gray = marker if marker.ndim == 2 else cv2.cvtColor(marker, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    # margin around marker to avoid touching image border (helps detection)
    margin = max(20, h // 8)
    label_pad = 40 if label else 0
    canvas_h = h + margin * 2 + label_pad
    canvas_w = w + margin * 2
    canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 255
    marker_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    y = margin
    x = margin
    canvas[y : y + h, x : x + w] = marker_bgr
    if label:
        cv2.putText(
            canvas,
            label,
            (8, y + h + label_pad - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            2,
        )
    cv2.imwrite(out_path, canvas)


def parse_args():
    p = argparse.ArgumentParser(description="Generate arUco marker images")
    p.add_argument("--ids", type=int, nargs="*", help="List of marker IDs to generate")
    p.add_argument(
        "--range",
        type=int,
        nargs=2,
        metavar=("START", "END"),
        help="Inclusive range of IDs",
    )
    p.add_argument("--count", type=int, help="Generate IDs 0..count-1")
    p.add_argument("--output-dir", default="test/assets", help="Output directory")
    p.add_argument(
        "--size", type=int, default=512, help="Marker size in pixels (square)"
    )
    p.add_argument(
        "--dict", type=str, default="DICT_4X4_50", help="arUco dictionary name"
    )
    p.add_argument("--label", action="store_true", help="Overlay ID label under marker")
    p.add_argument("--prefix", type=str, default="aruco", help="Output filename prefix")
    return p.parse_args()


def main():
    args = parse_args()
    ids = []
    if args.count is not None:
        ids.extend(list(range(0, args.count)))
    if args.range:
        start, end = args.range
        ids.extend(list(range(start, end + 1)))
    if args.ids:
        ids.extend(args.ids)
    # dedupe and sort
    ids = sorted(set(ids))
    if not ids:
        print("No IDs specified. Use --ids, --range or --count.")
        return 2

    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    try:
        ar_dict, dict_id = get_dictionary(args.dict)
    except Exception as e:
        print("Error creating arUco dictionary:", e)
        return 3

    created = []
    for mid in ids:
        try:
            marker = make_marker(ar_dict, dict_id, mid, args.size)
        except Exception as e:
            print(f"Failed to create marker {mid}: {e}")
            continue
        fname = f"{args.prefix}_{args.dict}_{mid}.png"
        out_path = os.path.join(out_dir, fname)
        label = f"ID {mid}" if args.label else None
        save_marker(marker, out_path, label=label)
        print("Wrote:", out_path)
        created.append(out_path)

    print(f"Generated {len(created)} marker(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
==================

これからは以下のコードをメインにしたい

import cv2
import cv2.aruco as aruco
from pathlib import Path

def generate_aruco_markers(output_folder="marker", num_markers=50, size=200):
    # 1. 保存先ディレクトリの作成 (pathlibを使用)
    save_dir = Path(output_folder)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 2. ArUco辞書の準備 (4x4, 50種類)
    # ※ OpenCVのバージョンにより API が異なる場合があるため最新の形式に対応
    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)

    print(f"Start generating {num_markers} markers into '{save_dir}'...")

    # 3. マーカーの生成と保存
    for marker_id in range(num_markers):
        # マーカー画像の生成
        marker_img = aruco.generateImageMarker(aruco_dict, marker_id, size)
        
        # パスの結合は / 演算子でスマートに記述
        file_path = save_dir / f"marker_{marker_id:02d}.png"
        
        # 保存 (imwriteは文字列パスを期待するため str に変換)
        cv2.imwrite(str(file_path), marker_img)
        
    print("All markers saved successfully.")

if __name__ == "__main__":
    generate_aruco_markers()
    
    
    ＝＝＝＝＝＝＝＝＝＝＝＝＝＝
    画像のサイズは昔のままでよい。背景は白でそこにマーカーが表示され、昔と同じようにラベルが左下に小さく表示されるようにしたい。もちろん生成の辞書の切り替えは任意にできるようにしたい