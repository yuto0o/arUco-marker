#!/usr/bin/env python3
"""
Generate arUco marker images.

Usage examples:
  python generate_aruco.py --ids 0 1 2 --output-dir marker --size 512 --label
  python generate_aruco.py --range 0 9 --dict DICT_5X5_100
  python generate_aruco.py --count 50
"""

import argparse
from pathlib import Path

import cv2
import cv2.aruco as aruco
import numpy as np

# 利用可能なArUco辞書のマッピング
_DICT_NAME_TO_ID = {
    "DICT_4X4_50": aruco.DICT_4X4_50,
    "DICT_4X4_100": aruco.DICT_4X4_100,
    "DICT_4X4_250": aruco.DICT_4X4_250,
    "DICT_4X4_1000": aruco.DICT_4X4_1000,
    "DICT_5X5_50": aruco.DICT_5X5_50,
    "DICT_5X5_100": aruco.DICT_5X5_100,
    "DICT_5X5_250": aruco.DICT_5X5_250,
    "DICT_5X5_1000": aruco.DICT_5X5_1000,
    "DICT_6X6_50": aruco.DICT_6X6_50,
    "DICT_6X6_100": aruco.DICT_6X6_100,
    "DICT_6X6_250": aruco.DICT_6X6_250,
    "DICT_6X6_1000": aruco.DICT_6X6_1000,
    "DICT_7X7_50": aruco.DICT_7X7_50,
    "DICT_7X7_100": aruco.DICT_7X7_100,
    "DICT_7X7_250": aruco.DICT_7X7_250,
    "DICT_7X7_1000": aruco.DICT_7X7_1000,
    "DICT_ARUCO_ORIGINAL": aruco.DICT_ARUCO_ORIGINAL,
}


def save_marker_with_margin(marker_img, out_path, label=None):
    """白い余白（マージン）と任意のラベルをつけてマーカー画像を保存する"""
    gray = (
        marker_img
        if marker_img.ndim == 2
        else cv2.cvtColor(marker_img, cv2.COLOR_BGR2GRAY)
    )
    h, w = gray.shape[:2]

    # マージンとラベル領域の計算 (画像境界に触れないように余白を作る)
    margin = max(20, h // 8)
    label_pad = 40 if label else 0
    canvas_h = h + margin * 2 + label_pad
    canvas_w = w + margin * 2

    # 白い背景のキャンバスを作成
    canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 255
    marker_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # キャンバスの中央にマーカーを配置
    y = margin
    x = margin
    canvas[y : y + h, x : x + w] = marker_bgr

    # 指定があれば左下にラベルを描画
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

    cv2.imwrite(str(out_path), canvas)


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
    p.add_argument("--output-dir", default="marker", help="Output directory")
    p.add_argument(
        "--size", type=int, default=512, help="Marker size in pixels (square)"
    )
    p.add_argument(
        "--dict", type=str, default="DICT_7X7_1000", help="arUco dictionary name"
    )
    p.add_argument("--label", action="store_true", help="Overlay ID label under marker")
    p.add_argument("--prefix", type=str, default="aruco", help="Output filename prefix")
    return p.parse_args()


def main():
    args = parse_args()

    # 生成するIDのリストを構築
    ids = []
    if args.count is not None:
        ids.extend(list(range(0, args.count)))
    if args.range:
        start, end = args.range
        ids.extend(list(range(start, end + 1)))
    if args.ids:
        ids.extend(args.ids)

    # 重複排除とソート
    ids = sorted(set(ids))
    if not ids:
        print("No IDs specified. Use --ids, --range or --count.")
        return

    # 保存先ディレクトリの作成 (pathlibを使用)
    save_dir = Path(args.output_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # ArUco辞書の取得
    dict_id = _DICT_NAME_TO_ID.get(args.dict)
    if dict_id is None:
        print(f"Error: Unknown arUco dictionary '{args.dict}'.")
        return

    try:
        aruco_dict = aruco.getPredefinedDictionary(dict_id)
    except Exception as e:
        print(f"Error creating arUco dictionary: {e}")
        return

    print(f"Start generating {len(ids)} markers into '{save_dir}'...")

    # マーカーの生成と保存ループ
    for marker_id in ids:
        try:
            # OpenCVの最新APIを使ってマーカー画像そのものを生成
            marker_img = aruco.generateImageMarker(aruco_dict, marker_id, args.size)

            # 保存ファイルパスの組み立て
            file_path = save_dir / f"{args.prefix}_{args.dict}_{marker_id:02d}.png"
            label_text = f"ID {marker_id}" if args.label else None

            # 白背景のキャンバスに乗せて保存
            save_marker_with_margin(marker_img, file_path, label_text)
            print(f"Wrote: {file_path}")

        except Exception as e:
            print(f"Failed to create marker {marker_id}: {e}")
            continue

    print("All markers saved successfully.")


if __name__ == "__main__":
    main()
