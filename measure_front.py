"""量車頭前緣：車頭「垂直」對著一面牆慢慢開到碰到，記下卡住時正前方 LiDAR 距離。

為什麼要量：回起點（park）時要開到離矮牆很近，前緣要準。
結果（2026-12-04，logs/20261204_180304_measure_front）：0.110 m = 前輪前緣（碰矮牆的是前輪；
夾爪比矮牆高，會伸到牆上方，俯視截圖量約 0.21 m）→ 寫進 sim.yaml geometry.footprint_low_front_m。

路線（2026-12-04 改）：先跑任務 2 到 cross_descend（下橋後停在橋中線 x≈0.51、y≈−1.42，車頭朝下牆 y=−2，
  正前方約 0.57 m，中間沒有障礙物），再朝下牆慢慢開。
  ⚠ 不再從起點直走：第一次量（logs/20261204_175359_measure_front）沿右牆往前時擦到右上方的大骰子，
    車子被推歪 20°，量到的是斜角碰牆，無效。骰子在 LiDAR 高度的切面比實際外形小，LiDAR 看不出會擦到。

場景：Task2_3_BridgeDoor。執行（在專案根目錄）：
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/measure_front.py
看到 "Waiting for Unity" 後按 Play。

量測流程：
  1. 任務 2 跑到 cross_descend（會上橋、下橋，約 35 秒）
  2. 朝下牆前進：每一步用正前方 ±25° 的牆線算「車頭跟牆垂直差幾度」，用角速度修正保持垂直；
     差超過 --max-tilt（預設 3°）就停車、這次量測作廢
  3. 正前方 > --approach（0.45 m）用 0.08 m/s，之後用 --creep（0.03 m/s），**不做防撞**
  4. odom 位置 1.5 秒內移動 < 5 mm → 碰到牆了
  5. 記錄：正前方 ±2° 距離中位數（= 最凸出的車頭部位在 laser 前方多遠）、碰到時的歪斜角度、debug 真實位置（只供分析）
  6. 倒車 0.3 m 離開
"""

import argparse
import math
import statistics
import time

from core.perception import wall_distance
from robot import Robot
from tasks.task2_bridge import Task2Bridge


def wall_tilt_deg(scan, max_range_m=1.5):
    """正前方那面牆跟「車頭垂直」差幾度（正 = 車頭偏左 / 逆時針）。看不到牆回傳 None。

    牆線在 laser 座標的方向角 ang（−90°~90°）：車頭剛好垂直時 ang = ±90°。
    車頭逆時針歪 δ → 牆看起來順時針轉 δ → ang = 90° − δ → (ang mod 180°) − 90° = −δ。
    """
    dist, ang, lin, n = wall_distance(scan, 0.0, 25.0, max_range_m)
    if dist is None or lin < 0.95 or n < 5:
        return None
    return -math.degrees((ang % math.pi) - math.pi / 2)


def main():
    parser = argparse.ArgumentParser(description="量車頭前緣位置（下橋後垂直慢慢開到碰下牆）")
    parser.add_argument("--config", default="sim")
    parser.add_argument("--approach", type=float, default=0.45, help="正前方小於這個距離就改用慢速（m）")
    parser.add_argument("--creep", type=float, default=0.03, help="靠近牆的慢速（m/s）")
    parser.add_argument("--max-tilt", type=float, default=3.0, help="車頭跟牆垂直最多差幾度，超過就中止（°）")
    parser.add_argument("--k-tilt", type=float, default=1.5, help="保持垂直的角速度增益（rad/s per rad）")
    parser.add_argument("--wait", type=float, default=None)
    args = parser.parse_args()

    with Robot(args.config, run_name="measure_front") as robot:
        log = robot.log
        robot.wait_ready(timeout=args.wait)

        # 1. 任務 2 跑到下橋
        report = Task2Bridge(robot).run(until="cross_descend")
        if "off_bridge" not in report["checkpoints"]:
            log.error("任務 2 沒有完成 cross_descend（%s），不量測", report["result"])
            return
        log.info("=" * 60)
        log.info("開始量車頭前緣：朝下牆前進，保持垂直（歪超過 %.1f° 就中止）", args.max_tilt)

        # 2～4. 朝牆前進
        start = robot.get_lidar(quiet=True).odom
        history, tilt, valid = [], 0.0, True
        t_end = time.monotonic() + 60
        while time.monotonic() < t_end:
            scan = robot.get_lidar(quiet=True)
            front = scan.front_distance(2)
            t = wall_tilt_deg(scan)
            if t is not None:
                tilt = t
            if abs(tilt) > args.max_tilt:
                robot.stop()
                log.error("車頭跟牆垂直差 %+.1f°（> %.1f°），量測作廢", tilt, args.max_tilt)
                valid = False
                break
            v = 0.08 if front > args.approach else args.creep
            w = max(-0.2, min(0.2, -args.k_tilt * math.radians(tilt)))   # 偏左（正）→ 往右轉
            robot.drive(v, w)
            now = time.monotonic()
            history.append((now, scan.odom.x, scan.odom.y))
            history = [h for h in history if now - h[0] <= 1.5]
            travelled = math.hypot(scan.odom.x - start.x, scan.odom.y - start.y)
            if travelled > 1.0:
                log.warning("走了 %.2f m 還沒碰到牆，停止", travelled)
                valid = False
                break
            if v == args.creep and now - history[0][0] >= 1.4:
                moved = math.hypot(scan.odom.x - history[0][1], scan.odom.y - history[0][2])
                if moved < 0.005:
                    log.info("1.5 秒只移動 %.4f m → 碰到牆了（正前方 %.3f m，歪 %+.1f°）", moved, front, tilt)
                    break
            time.sleep(0.05)
        robot.stop()
        time.sleep(0.5)

        # 5. 記錄
        fronts, tilts = [], []
        for _ in range(10):
            s = robot.get_lidar(quiet=True)
            fronts.append(s.front_distance(2))
            t = wall_tilt_deg(s)
            if t is not None:
                tilts.append(t)
            time.sleep(0.05)
        front = statistics.median(fronts)
        tilt = statistics.median(tilts) if tilts else None
        truth = s.debug_true_pose
        result = {"valid": valid, "front_edge_m": front, "tilt_deg": tilt, "front_samples": fronts,
                  "odom": str(s.odom), "debug_true_pose": str(truth), "creep_mps": args.creep}
        log.info("=" * 60)
        log.info("%s：卡住時正前方距離（中位數）%.3f m，車頭跟牆垂直差 %s",
                 "量測有效" if valid else "⚠ 量測無效", front, f"{tilt:+.1f}°" if tilt is not None else "?")
        log.info("→ 車頭最凸出的部位約在 laser 前方 %.3f m（目前 sim.yaml 低處前緣 = %.2f m）",
                 front, float(robot.cfg["geometry"].get("footprint_low_front_m", robot.cfg["geometry"]["footprint_m"][0])))
        log.info("debug 真實位置（只供分析）：%s（下牆 y = −2.0 → laser 到牆 %.3f m）",
                 truth, truth.y + 2.0 if truth else float("nan"))
        robot.save_json("measure_front.json", result)

        # 6. 倒車離開
        back_start = robot.get_lidar(quiet=True).odom
        t_end = time.monotonic() + 6
        while time.monotonic() < t_end:
            s = robot.get_lidar(quiet=True)
            if math.hypot(s.odom.x - back_start.x, s.odom.y - back_start.y) >= 0.3:
                break
            robot.drive(-0.1, 0.0)
            time.sleep(0.05)
        robot.stop()
        log.info("已倒車離開牆。結果存在 %s", robot.run_dir / "measure_front.json")


if __name__ == "__main__":
    main()
