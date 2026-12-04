"""夾取測試：車子自己開到藍熊貓前，試手臂放低 → 夾 → 抬起，每一步拍照（找出夾得起來的手臂姿勢）。

場景：Task1_Panda。執行（在專案根目錄）：
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/grasp_probe.py
看到 "Waiting for Unity" 後按 Play，然後不要碰鍵盤；可以開 Scene 視窗看夾爪有沒有夾到熊貓。

流程：
  1. 記住起點（朝 −x，藍熊貓在左邊 0.85 m）；手臂抬起 120/150/50（不擋相機）
  2. 繞 laser 原地左轉 90°（arc_turn laser_radius 0：起點貼牆，繞右側轉軸轉會撞牆；繞 laser 轉車身不會碰到）
     → 車頭朝熊貓
  3. YOLO（models/panda_sim.pt）找熊貓，算方位；往前開到 laser 離熊貓 --dist 公尺（odom 量距離）
  4. 夾爪張開（--open），手臂依序放低 --sweep 的 axis1 角度，每個拍照
  5. 在 --grab 的 axis1 角度夾起來（gripper --close）→ 抬到 120 → 拍照；YOLO 看熊貓還在不在原來的平台上
結果：logs/<時間>_grasp_probe/grasp_steps.jpg（每一步的相機畫面）
"""

import argparse
import math
import time

import cv2
import numpy as np

from config_util import load_task_config
from core import motion
from core.context import TaskContext
from robot import Robot

BLUE_PANDA = (1.45, 0.80)       # 地圖座標（場景檔）；只用來算「要往前開多少」的初始值


def detect(model, img, conf=0.4):
    """回傳最有信心的熊貓框 (x1, y1, x2, y2, conf) 或 None。"""
    r = model.predict(img, conf=conf, device=0, verbose=False)[0]
    best = None
    for b in r.boxes:
        c = float(b.conf)
        if best is None or c > best[4]:
            best = (*[float(v) for v in b.xyxy[0]], c)
    return best


def main():
    parser = argparse.ArgumentParser(description="夾取測試（藍熊貓）")
    parser.add_argument("--config", default="sim")
    parser.add_argument("--dist", type=float, default=0.40, help="laser 停在離熊貓幾公尺")
    parser.add_argument("--sweep", default="90,60,40,20,10,0", help="夾爪張開時依序放低的 axis1 角度")
    parser.add_argument("--grab", type=float, default=10, help="在這個 axis1 角度夾")
    parser.add_argument("--axis2", type=float, default=150)
    parser.add_argument("--open", type=float, default=100, help="張開的 gripper 角度（越大越開）")
    parser.add_argument("--close", type=float, default=0, help="夾緊的 gripper 角度")
    parser.add_argument("--wait", type=float, default=None)
    args = parser.parse_args()

    from ultralytics import YOLO
    from pathlib import Path
    model = YOLO(str(Path(__file__).resolve().parent / "models" / "panda_sim.pt"))

    with Robot(args.config, run_name="grasp_probe") as robot:
        log = robot.log
        robot.wait_ready(timeout=args.wait)
        ctx = TaskContext(robot, load_task_config(robot.cfg), "grasp_probe")
        ctx.start_task_timer(400)
        ctx.remember_home()
        tiles = []

        def snap(label):
            img = robot.get_image_array(quiet=True)
            det = detect(model, img)
            vis = img.copy()
            if det:
                x1, y1, x2, y2, c = det
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            tile = cv2.resize(vis, (320, 240))
            cv2.rectangle(tile, (0, 0), (320, 24), (0, 0, 0), -1)
            cv2.putText(tile, label, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            tiles.append(tile)
            log.info("📷 %s：熊貓 %s", label, f"框 {[round(v) for v in det[:4]]} 信心 {det[4]:.2f}" if det else "沒看到")
            return det

        log.info("手臂抬起 120/%g/50（不擋相機）", args.axis2)
        robot.set_arm(axis1=120, axis2=args.axis2, gripper=50)
        snap("start")

        # 繞 laser 原地左轉 90° → 車頭朝 −y（熊貓）
        r = motion.arc_turn(ctx, 90, speed=0.08, laser_radius_m=0.0)
        log.info("轉向：%s", r.short())
        det = snap("turned")
        if det:
            u = (det[0] + det[2]) / 2
            bearing = math.degrees(math.atan((320 - u) / 408))   # 相機焦距約 408 px（label_panda 擬合）
            log.info("熊貓在畫面 u=%.0f → 方位 %+.1f°（左正）", u, bearing)
            if abs(bearing) > 2:
                # 車尾離後面的牆只有約 6 cm：做淨空檢查，空間不夠就不修（偏一點夾爪還是夾得到）
                t = motion.turn_by(ctx, bearing)
                log.info("對準熊貓：%s", t.short())

        pose = ctx.pose()
        dist_now = math.hypot(BLUE_PANDA[0] - pose.x, BLUE_PANDA[1] - pose.y)
        go = dist_now - args.dist
        log.info("離熊貓約 %.2f m（odom + 場景位置），往前 %.2f m 停在 %.2f m", dist_now, go, args.dist)
        if go > 0.02:
            log.info("前進：%s", motion.drive_distance(ctx, go, 0.1, front_stop_m=0.0, low_obstacle=True).short())
        snap(f"at {args.dist:.2f}m")

        # 夾爪張開，手臂依序放低
        for a1 in [float(v) for v in args.sweep.split(",")]:
            robot.set_arm(axis1=a1, axis2=args.axis2, gripper=args.open)
            snap(f"open a1={a1:g}")
        # 夾
        robot.set_arm(axis1=args.grab, axis2=args.axis2, gripper=args.open)
        snap(f"grab pos a1={args.grab:g}")
        robot.set_arm(axis1=args.grab, axis2=args.axis2, gripper=args.close)
        snap(f"closed g={args.close:g}")
        robot.set_arm(axis1=120, axis2=args.axis2, gripper=args.close)
        time.sleep(0.5)
        det = snap("lifted a1=120")
        log.info("抬起後 YOLO：%s（看到熊貓不代表失敗，可能在夾爪裡；請看 Scene 視窗確認）",
                 "看到熊貓" if det else "沒看到熊貓")

        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        out = robot.run_dir / "grasp_steps.jpg"
        cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
        log.info("完成：每一步的相機畫面 → %s", out)


if __name__ == "__main__":
    main()
