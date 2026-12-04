"""任務 1 準備：一邊收集相機畫面，一邊用 YOLO 即時辨識（看預訓練模型能不能直接認出熊貓）。

⚠ 這支程式「不會開車」：車子由你用鍵盤 I/J/K/L 開（先點一下 Unity 的 Game 畫面）。
   這是收集資料 / 測試辨識用的，不是任務程式（任務程式不可以手動控制）。

場景：Task1_Panda。執行（在專案根目錄）：
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/collect_panda.py
看到 "Waiting for Unity" 後按 Play，再點 Game 畫面用鍵盤開車，繞到每隻熊貓附近、不同距離和角度。
按 Ctrl+C 或時間到就結束。

每 --interval 秒：
  1. 拍一張相機畫面（Robot 會存到 logs/<時間>/images/img_XXXX.jpg，之後可以拿來標註、訓練 YOLO）
  2. 掃一次 LiDAR（存 debug 真實位置，之後分析「離熊貓多遠時認得出來」，不拿來控制）
  3. YOLO 辨識（預設 COCO 的 yolov8n，所有類別、信心 ≥ --conf），畫框存到 logs/<時間>/det/
  4. 終端機印出這張認到什麼（熊貓最可能被認成 teddy bear）
結束時存 detections.json（每張圖的偵測結果 + 真實位置），並印出統計。

熊貓位置（從場景檔 Assets/Scenes/Task1_Panda.unity 讀出，地圖座標 = (Unity z, −Unity x)）：
  藍（Panda_LocalTest）(1.45, 0.80)、橘 (1.45, −0.80)、綠 (0.10, −0.26，比較高)、
  粉 (−1.37, −1.58)、紫 (−1.67, 1.65)、灰 (−0.15, 0.00)
"""

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import cv2

from robot import Robot

TEAM_DIR = Path(__file__).resolve().parent

# 熊貓位置（地圖座標，m）：只用來在 log 裡算「離最近的熊貓多遠」，給事後分析
PANDAS = {"blue": (1.45, 0.80), "orange": (1.45, -0.80), "green": (0.10, -0.26),
          "pink": (-1.37, -1.58), "purple": (-1.67, 1.65), "gray": (-0.15, 0.00)}


def nearest_panda(pose):
    """（只供分析）用 debug 真實位置算最近的熊貓：(名字, 距離 m, 方位 °，左正)。"""
    if pose is None:
        return None
    best = None
    for name, (x, y) in PANDAS.items():
        d = math.hypot(x - pose.x, y - pose.y)
        bearing = math.degrees(math.atan2(math.sin(math.atan2(y - pose.y, x - pose.x) - pose.yaw),
                                          math.cos(math.atan2(y - pose.y, x - pose.x) - pose.yaw)))
        if best is None or d < best[1]:
            best = (name, d, bearing)
    return best


def main():
    parser = argparse.ArgumentParser(description="收集相機畫面 + YOLO 即時辨識（鍵盤開車）")
    parser.add_argument("--config", default="sim")
    parser.add_argument("--model", default=str(TEAM_DIR / "models" / "yolov8n.pt"), help="YOLO 權重")
    parser.add_argument("--conf", type=float, default=0.10, help="信心門檻（先放低，看它把熊貓認成什麼）")
    parser.add_argument("--interval", type=float, default=0.5, help="每幾秒拍一張")
    parser.add_argument("--seconds", type=float, default=180, help="最多收集幾秒")
    parser.add_argument("--arm", default="120,150,50",
                        help="開始前把手臂設成這個姿勢 axis1,axis2,gripper（預設 120/150/50：夾爪收起來，不擋相機；"
                             "設成 none 就不動手臂）")
    parser.add_argument("--wait", type=float, default=None)
    args = parser.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model)

    with Robot(args.config, run_name="collect_panda") as robot:
        log = robot.log
        robot.wait_ready(timeout=args.wait)
        if args.arm.lower() != "none":
            a1, a2, g = (float(v) for v in args.arm.split(","))
            log.info("手臂設成 %g/%g/%g（夾爪收起來不擋相機），約 5 秒……", a1, a2, g)
            robot.set_arm(axis1=a1, axis2=a2, gripper=g)
        det_dir = robot.run_dir / "det"
        det_dir.mkdir(parents=True, exist_ok=True)
        log.info("YOLO 權重 %s（類別 %d 個），信心門檻 %.2f；現在可以點 Game 畫面用 I/J/K/L 開車",
                 args.model, len(model.names), args.conf)
        records, counts = [], Counter()
        end = time.monotonic() + args.seconds
        try:
            while time.monotonic() < end:
                t0 = time.monotonic()
                img = robot.get_image_array(quiet=True)
                scan = robot.get_lidar(quiet=True)
                truth = scan.debug_true_pose
                res = model.predict(img, conf=args.conf, device=0, verbose=False)[0]
                dets = []
                for box in res.boxes:
                    cls = model.names[int(box.cls)]
                    x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
                    dets.append({"cls": cls, "conf": round(float(box.conf), 3),
                                 "xyxy": [round(x1), round(y1), round(x2), round(y2)]})
                    counts[cls] += 1
                idx = robot._image_count
                cv2.imwrite(str(det_dir / f"det_{idx:04d}.jpg"), res.plot())
                near = nearest_panda(truth)
                rec = {"image": f"images/img_{idx:04d}.jpg", "detections": dets,
                       "debug_true_pose": str(truth) if truth else None,
                       "true_xyyaw": [truth.x, truth.y, truth.yaw] if truth else None,
                       "odom_xyyaw": [scan.odom.x, scan.odom.y, scan.odom.yaw] if scan.odom else None,
                       "nearest_panda": {"name": near[0], "dist_m": round(near[1], 2), "bearing_deg": round(near[2], 1)}
                       if near else None}
                records.append(rec)
                summary = "、".join(f"{d['cls']} {d['conf']:.2f}" for d in dets) or "（沒認到東西）"
                near_txt = f"最近熊貓 {near[0]} {near[1]:.2f} m、方位 {near[2]:+.0f}°" if near else ""
                log.info("#%04d %s ｜ %s", idx, summary, near_txt)
                time.sleep(max(0.0, args.interval - (time.monotonic() - t0)))
        except KeyboardInterrupt:
            log.info("Ctrl+C：結束收集")
        robot.save_json("detections.json", records)
        log.info("=" * 60)
        log.info("共 %d 張；各類別被偵測次數：%s", len(records), dict(counts.most_common()))
        teddy = [r for r in records if any(d["cls"] == "teddy bear" for d in r["detections"])]
        close = [r for r in records if r["nearest_panda"] and abs(r["nearest_panda"]["bearing_deg"]) < 25
                 and r["nearest_panda"]["dist_m"] < 1.5]
        log.info("有 teddy bear 的 %d 張；熊貓在畫面中間（±25°）且 1.5 m 內的 %d 張，其中認到 teddy bear 的 %d 張",
                 len(teddy), len(close), sum(1 for r in close if r in teddy))
        log.info("原始畫面：%s；畫框結果：%s", robot.run_dir / "images", det_dir)


if __name__ == "__main__":
    main()
