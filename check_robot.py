"""WildBot 模擬器自動檢查（實測清單中打 ★ 的項目）。

執行方式（在專案根目錄）：
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/check_robot.py
看到「現在可以在 Unity 按 Play」後，在 Unity 按 Play。

檢查項目：
  1. 4 個通道都能連線
  2. 相機：連拍 10 張，確認 640x480 JPEG，量每張耗時（約略 FPS）
  3. LiDAR：連掃 10 次，確認射線數 / 角度 / 距離範圍，量耗時
  4. 前進 0.2 m/s × 2 秒：量實際速度（車速設定）、位移方向是否等於 laser 前方
  5. 原地左轉 0.5 rad/s × 2 秒：確認「左轉 = yaw 增加」、轉速是否正確
  6. 停車：停車後 1 秒內不應再移動
  7. 回到起點附近（右轉回來、倒車回來）
  8. 手臂：送出預設姿勢 30/150/50（手臂不會大動），確認通道與 5 秒回傳

⚠ 這支程式會用 Unity 的「真實位置」（debug_true_pose）來判斷結果，
   這是允許的 debug 用途；任務程式不可以用它導航。

選項：
  --no-drive   不移動車子（只測連線、相機、LiDAR、手臂）
  --no-arm     不測手臂
  --speed      前進測試速度（預設 0.2 m/s）
"""

import argparse
import json
import math
import statistics
import sys
import time

from robot import Robot, wrap_rad

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"


class Checker:
    def __init__(self, robot):
        self.robot = robot
        self.log = robot.log
        self.results = []   # [(編號, 名稱, 結果, 說明, 數據)]

    def record(self, number, name, status, message, data=None):
        self.results.append({"item": number, "name": name, "status": status,
                             "message": message, "data": data or {}})
        level = {PASS: "info", SKIP: "info", WARN: "warning", FAIL: "error"}[status]
        getattr(self.log, level)("【%s】%s：%s — %s", number, name, status, message)

    def pose(self):
        """回傳 (真實位置, odom)。真實位置只拿來檢查。"""
        scan = self.robot.get_lidar()
        return scan.debug_true_pose, scan.odom

    # ---------------------------------------------------------------
    def check_camera(self, count=10):
        sizes, latencies, failures = set(), [], 0
        for _ in range(count):
            try:
                start = time.monotonic()
                jpeg = self.robot.get_image()
                latencies.append(time.monotonic() - start)
                sizes.add(self.robot.last_image_size)
                if not jpeg.endswith(b"\xff\xd9"):
                    failures += 1
            except Exception as error:   # noqa: BLE001
                failures += 1
                self.log.error("相機失敗：%s", error)
        if not latencies:
            self.record("2", "相機", FAIL, "一張都沒拿到")
            return
        mean = statistics.mean(latencies)
        data = {"count": len(latencies), "failures": failures, "sizes": sorted(map(str, sizes)),
                "latency_mean_s": mean, "latency_max_s": max(latencies), "approx_fps": 1 / mean}
        ok = failures == 0 and sizes == {(640, 480)}
        self.record("2", "相機", PASS if ok else WARN,
                    f"{len(latencies)} 張，尺寸 {sizes}，平均耗時 {mean:.3f} 秒（約 {1/mean:.1f} 張/秒），"
                    f"失敗 {failures}。請打開 log/images/ 確認畫面是車子前方", data)

    def check_lidar(self, count=10):
        cfg = self.robot.cfg["lidar"]
        scans, latencies = [], []
        for _ in range(count):
            start = time.monotonic()
            scans.append(self.robot.get_lidar())
            latencies.append(time.monotonic() - start)
        scan = scans[-1]
        step = (scan.raw_angles_deg[1] - scan.raw_angles_deg[0]) if len(scan.raw_angles_deg) > 1 else None
        problems = []
        if len(scan.ranges) != int(cfg["expected_ray_count"]):
            problems.append(f"射線數 {len(scan.ranges)} ≠ {cfg['expected_ray_count']}")
        if abs(scan.max_range - float(cfg["expected_max_range"])) > 1e-3:
            problems.append(f"maxRange {scan.max_range} ≠ {cfg['expected_max_range']}")
        if abs(scan.min_range - float(cfg["expected_min_range"])) > 1e-3:
            problems.append(f"minRange {scan.min_range} ≠ {cfg['expected_min_range']}")
        hits = len(scan.valid_indices())
        if hits == 0:
            problems.append("完全沒有打到物體")
        if scan.odom is None:
            problems.append("沒有 odom 資料")
        if scan.debug_true_pose is None:
            problems.append("沒有 debug 真實位置（後面的移動檢查無法判斷）")
        mean = statistics.mean(latencies)
        directions = {name: scan.sector_min(a - 15, a + 15)
                      for name, a in (("前", 0), ("左", 90), ("後", 180), ("右", -90))}
        data = {"rays": len(scan.ranges), "step_deg": step, "min_range": scan.min_range,
                "max_range": scan.max_range, "hits": hits, "latency_mean_s": mean,
                "nearest_by_direction_m": directions,
                "angle_of_index0_deg": scan.angles_deg[0],
                "angle_of_middle_index_deg": scan.angles_deg[len(scan.angles_deg) // 2]}
        msg = (f"{len(scan.ranges)} 條，間隔 {step}°，範圍 {scan.min_range}~{scan.max_range} m，命中 {hits}，"
               f"平均耗時 {mean:.3f} 秒；前/左/後/右最近 "
               + "/".join(f"{v:.2f}" for v in directions.values()) + " m")
        self.record("3", "LiDAR", FAIL if problems else PASS,
                    msg + ("；問題：" + "、".join(problems) if problems else ""), data)
        return not problems

    def check_forward(self, speed, seconds=2.0):
        truth0, odom0 = self.pose()
        self.robot.drive_for(speed, 0.0, seconds)
        time.sleep(0.5)                       # 等車子停穩
        truth1, odom1 = self.pose()
        dx, dy = truth1.x - truth0.x, truth1.y - truth0.y
        distance = math.hypot(dx, dy)
        measured = distance / seconds
        expected_distance = abs(speed) * seconds
        data = {"command_mps": speed, "seconds": seconds, "distance_m": distance,
                "measured_mps": measured, "truth_before": vars(truth0), "truth_after": vars(truth1),
                "odom_error_after_m": odom1.distance_to(truth1) if odom1 else None}
        # (1) 速度
        ratio = distance / expected_distance if expected_distance else 0
        if distance < 0.05:
            self.record("4a", "車速", FAIL, f"車子幾乎沒動（{distance:.3f} m）：輪子通道或場景設定有問題", data)
            return False
        status = PASS if 0.8 <= ratio <= 1.2 else WARN
        self.record("4a", "車速", status,
                    f"指令 {speed} m/s × {seconds} 秒，實際走 {distance:.3f} m（{measured:.3f} m/s，"
                    f"為預期的 {ratio*100:.0f}%）", data)
        # (2) 位移方向 vs laser 前方
        move_heading = math.atan2(dy, dx)
        diff = math.degrees(wrap_rad(move_heading - truth0.yaw))
        data2 = {"move_heading_deg": math.degrees(move_heading), "laser_yaw_deg": truth0.yaw_deg,
                 "difference_deg": diff}
        if abs(diff) <= 10:
            self.record("4b", "laser 前方 = 前進方向", PASS, f"差 {diff:.1f}°", data2)
        elif abs(abs(diff) - 180) <= 10:
            self.record("4b", "laser 前方 = 前進方向", FAIL,
                        f"差 {diff:.1f}°：laser 朝向車子後方，LiDAR 角度要再轉 180°", data2)
        else:
            self.record("4b", "laser 前方 = 前進方向", WARN,
                        f"差 {diff:.1f}°：laser 與車子前進方向有夾角，需要在 config 加偏移", data2)
        return True

    def check_turn(self, angular, seconds=2.0):
        truth0, odom0 = self.pose()
        self.robot.drive_for(0.0, angular, seconds)
        time.sleep(0.5)
        truth1, odom1 = self.pose()
        dyaw = wrap_rad(truth1.yaw - truth0.yaw)
        expected = angular * seconds
        data = {"command_radps": angular, "seconds": seconds, "yaw_change_deg": math.degrees(dyaw),
                "expected_deg": math.degrees(expected),
                "odom_yaw_change_deg": math.degrees(wrap_rad(odom1.yaw - odom0.yaw)) if odom1 else None,
                "position_shift_m": truth1.distance_to(truth0)}
        if abs(dyaw) < math.radians(5):
            self.record("5", "轉向方向", FAIL, f"幾乎沒轉（{math.degrees(dyaw):.1f}°）", data)
            return
        same_sign = (dyaw > 0) == (expected > 0)
        ratio = dyaw / expected
        if not same_sign:
            self.record("5", "轉向方向", FAIL,
                        f"指令左轉，實際 yaw 變化 {math.degrees(dyaw):.1f}°（方向相反！robot.py 的轉向符號要改）",
                        data)
        else:
            status = PASS if 0.8 <= ratio <= 1.2 else WARN
            self.record("5", "轉向方向", status,
                        f"指令 {angular} rad/s × {seconds} 秒 = 預期 {math.degrees(expected):.1f}°，"
                        f"實際 {math.degrees(dyaw):.1f}°（{ratio*100:.0f}%）；轉動中心位移 "
                        f"{data['position_shift_m']:.3f} m", data)

    def check_stopped(self):
        truth0, _ = self.pose()
        time.sleep(1.0)
        truth1, _ = self.pose()
        drift = truth1.distance_to(truth0)
        dyaw = abs(math.degrees(wrap_rad(truth1.yaw - truth0.yaw)))
        ok = drift < 0.02 and dyaw < 1
        self.record("6", "停車", PASS if ok else WARN,
                    f"停車後 1 秒位移 {drift:.3f} m、轉動 {dyaw:.2f}°",
                    {"drift_m": drift, "yaw_drift_deg": dyaw})

    def check_arm(self):
        start = time.monotonic()
        try:
            result = self.robot.set_arm()      # 預設姿勢 30/150/50
        except Exception as error:   # noqa: BLE001
            self.record("8", "手臂通道", FAIL, f"沒有收到結果：{error}")
            return
        elapsed = time.monotonic() - start
        err = result.max_error()
        status = PASS if err < 5 else WARN
        self.record("8", "手臂通道", status,
                    f"{elapsed:.1f} 秒後收到結果；實際與目標最大差 {err:.1f}°"
                    + ("" if err < 5 else "（手臂沒有到位，可能力量不足或被擋住）"),
                    {"elapsed_s": elapsed, "max_error_deg": err, "names": result.names,
                     "before": result.before, "target": result.target, "after": result.after,
                     "home": result.home})

    # ---------------------------------------------------------------
    def summary(self):
        lines = ["", "=" * 70, "檢查結果總表", "=" * 70]
        for r in self.results:
            lines.append(f"[{r['status']:4s}] {r['item']:>3s} {r['name']}：{r['message']}")
        lines.append("=" * 70)
        counts = {s: sum(r["status"] == s for r in self.results) for s in (PASS, WARN, FAIL, SKIP)}
        lines.append(f"PASS {counts[PASS]}  WARN {counts[WARN]}  FAIL {counts[FAIL]}  SKIP {counts[SKIP]}")
        lines.append(f"詳細資料：{self.robot.run_dir}")
        text = "\n".join(lines)
        print(text, flush=True)
        (self.robot.run_dir / "summary.txt").write_text(text + "\n", encoding="utf-8")
        self.robot.save_json("summary.json", self.results)
        return counts[FAIL] == 0


def main():
    parser = argparse.ArgumentParser(description="WildBot 模擬器自動檢查")
    parser.add_argument("--config", default="sim")
    parser.add_argument("--no-drive", action="store_true", help="不移動車子")
    parser.add_argument("--no-arm", action="store_true", help="不測手臂")
    parser.add_argument("--speed", type=float, default=0.2, help="前進測試速度 m/s（預設 0.2）")
    parser.add_argument("--turn", type=float, default=0.5, help="轉向測試角速度 rad/s（預設 0.5，左轉）")
    parser.add_argument("--wait", type=float, default=None, help="等 Unity 連線秒數（預設看設定檔）")
    args = parser.parse_args()

    with Robot(args.config, run_name="check_robot") as robot:
        checker = Checker(robot)
        robot.wait_ready(timeout=args.wait)
        checker.record("1", "連線", PASS, "wheel / camera / lidar / arm 全部連上")
        time.sleep(1.0)                      # 等 Unity 物理穩定

        checker.check_camera()
        lidar_ok = checker.check_lidar()

        if args.no_drive:
            for item, name in (("4", "前進"), ("5", "轉向"), ("6", "停車"), ("7", "回起點")):
                checker.record(item, name, SKIP, "--no-drive")
        elif not lidar_ok:
            checker.record("4-7", "移動測試", SKIP, "LiDAR 檢查沒過，沒有位置資料可以判斷")
        else:
            start_truth, _ = checker.pose()
            if checker.check_forward(args.speed):
                checker.check_turn(args.turn)
                checker.check_stopped()
                # 回到起點附近：先轉回來，再倒車
                robot.drive_for(0.0, -args.turn, 2.0)
                robot.drive_for(-args.speed, 0.0, 2.0)
                time.sleep(0.5)
                end_truth, _ = checker.pose()
                back = end_truth.distance_to(start_truth)
                checker.record("7", "回起點", PASS if back < 0.15 else WARN,
                               f"距離出發點 {back:.3f} m，朝向差 "
                               f"{math.degrees(wrap_rad(end_truth.yaw - start_truth.yaw)):.1f}°",
                               {"distance_m": back})

        if args.no_arm:
            checker.record("8", "手臂通道", SKIP, "--no-arm")
        else:
            checker.check_arm()

        ok = checker.summary()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
