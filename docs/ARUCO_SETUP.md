# カメラと arUco 検出のセットアップ

このリポジトリに、ロボコンでの実地検証用の最小スクリプトを追加しました。

追加ファイル:

- `requirements.txt` : `opencv-contrib-python`, `numpy`
- `tools/camera_test.py` : カメラ接続の動作確認
- `tools/detect_aruco_qr.py` : ライブ検出デモ（arUco優先）
- `qrcode/detectors/aruco_detector.py` : arUco ラッパー
- `qrcode/detectors/qr_detector.py` : QR ラッパー（補助）

- `tools/generate_aruco.py` : arUco マーカー画像を生成するユーティリティ

すぐに始める手順（Linux）:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# カメラ接続確認（ウィンドウ表示）
python tools/camera_test.py --camera 0

# arUco + QR のライブ検出（ウィンドウ表示）
python tools/detect_aruco_qr.py --camera 0
```

# arUco 画像生成の例
```
python tools/generate_aruco.py --ids 0 1 2 --output-dir test/assets --size 512 --label
```


ヘッドレス環境で動かす場合は `--no-display` を付けて実行し、端末ログで検出を確認してください。

ヒント:
- 検出がうまくいかない場合、照明やマーカーの距離・角度を調整してください。
- arUco の辞書は `--dict` オプションで変更できます（例: `DICT_5X5_100`）。
