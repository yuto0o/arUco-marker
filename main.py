import cv2
import cv2.aruco as aruco


def detect_aruco_from_camera(camera_index: int = 0):
    # カメラオープン
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("カメラを開けませんでした")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # 使用する辞書を指定（実際に使うマーカーに合わせて変更）
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_100)
    parameters = aruco.DetectorParameters()
    detector = aruco.ArucoDetector(dictionary, parameters)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("フレーム取得に失敗しました")
            break

        # グレースケールに変換
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # マーカー検出
        corners, ids, rejected = detector.detectMarkers(gray)

        if ids is not None and len(ids) > 0:
            # 検出結果を描画
            aruco.drawDetectedMarkers(frame, corners, ids)

            for i, corner in enumerate(corners):
                marker_id = int(ids[i][0])
                pts = corner[0]  # shape: (4, 2)  [x, y]

                # 四隅の座標
                print(f"ID {marker_id} のコーナー座標:")
                for j, (x, y) in enumerate(pts):
                    print(f"  corner{j}: ({x:.1f}, {y:.1f})")

                # 中心座標（重心）
                cx = pts[:, 0].mean()
                cy = pts[:, 1].mean()
                print(f"  center : ({cx:.1f}, {cy:.1f})")

        # 結果表示
        cv2.imshow("Aruco Detection (Camera)", frame)

        # q で終了
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    detect_aruco_from_camera(1)
