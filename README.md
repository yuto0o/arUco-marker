# arUcoマーカーで見つけたい

## 概要
このリポジトリは、arUco マーカーと QR コードのライブ検出を行うデモです。

## 環境構築

以下では、`uv` コマンドが使える場合と使えない場合で分けて手順を示します。

### A. `uv` が使える人

- 依存関係を同期/インストールする:
```bash
uv sync
```

- マーカーを生成する（プロジェクトルートから実行）:
```bash
python -m tools.generate_aruco --range 0 9
```
または、`tools` ディレクトリに移動して実行:
```bash
cd tools
python generate_aruco.py --range 0 9
```
このコマンドで 0 から 9 までの 10 枚のマーカーが生成されます。

- カメラで検出を行う（`uv` を使う例）:
```bash
uv run python -m tools.detect_aruco_qr --camera=1
```

### B. `uv` が使えない人

- 仮想環境を作って依存関係をインストール（`requirements.txt` を使用）:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- マーカーを生成する（プロジェクトルートから実行）:
```bash
python -m tools.generate_aruco --range 0 9
```
または `tools` ディレクトリで:
```bash
cd tools
python generate_aruco.py --range 0 9
```

- カメラで検出を行う（`uv` がない場合）:
```bash
python -m tools.detect_aruco_qr --camera=1
```

## カメラ番号について

- `--camera=0` : ノートパソコンやディスプレイ正面に内蔵されているカメラ（フロントカメラ）を指します。
- `--camera=1` : USB 接続した外付けカメラを指します。複数のカメラがある場合は番号がさらに続きます（`2`, `3`, ...）。

## 補足

- GUI 表示を無効にしてヘッドレス実行するには `--no-display` オプションを付けます（CI や SSH 実行時に便利）。


