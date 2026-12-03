"""WildBot 模擬器自動檢查（實測清單中打 ★ 的項目）。

執行方式（在專案根目錄）：
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/check_robot.py
看到「現在可以在 Unity 按 Play」後，在 Unity 按 Play。

檢查項目：
  1. 4 個通道都能連線
  2. 相機：連拍 10 張，確認 640x480 JPEG，量每張耗時（約略 FPS）
  3. LiDAR：連掃 10 次，確認射線數 / 角度 / 距離範圍，量耗時
  4. 前進 0.2 m/s × 2 秒：量實際速度（車速設定）、位移方向是否等於 laser 前方
     （可加 --pre-forward 再往前走一段，離開起點附近的牆）
  5. 轉向：三種轉速（預設 0.25 / 0.5 / 1.0 rad/s），每種「左轉 45° 再右轉 45°」。
     每次轉之前用 core.perception.turn_clearance 檢查：車身矩形（config geometry.footprint_m）
     繞轉軸轉過整個角度，途中離 LiDAR 點至少 --clearance 公尺，不夠就跳過。
     （跟任務程式用同一套判斷；可以分辨「左轉可以、右轉會掃到牆」）
     分開列出「真實 yaw 變化」和「odom yaw 變化」（odom yaw 是指令累加，被擋住時會不準），
     以及 laser 位移、推算的轉軸位置（相對 laser：前方 / 左方幾公尺）。
  6. 停車：停車後 1 秒內不應再移動
  7. 回到起點附近（倒車回去，用 odom 距離，並檢查後方淨空）
  8. 手臂：送出預設姿勢 30/150/50（手臂不會大動），確認通道與 5 秒回傳

⚠ 這支程式會用 Unity 的「真實位置」（debug_true_pose）來判斷結果，
   這是允許的 debug 用途；任務程式不可以用它導航。

選項：
  --no-drive      不移動車子（只測連線、相機、LiDAR、手臂）
  --no-arm        不測手臂
  --speed         前進測試速度（預設 0.2 m/s）
  --pre-forward   前進測試後再往前走幾公尺才測轉向（預設 0；起點貼牆，建議 0.3～0.5）
  --turn-rates    轉向測試的角速度（rad/s，預設 0.25 0.5 1.0）
  --turn-angle    每次轉幾度（預設 45）
  --clearance     轉向途中車身離障礙物至少幾公尺（預設用 config monitors.turn_clear_margin_m）
"""

import argparse
import json
import math
import statistics
import sys
import time

from core.perception import turn_clearance
from robot import Robot, wrap_rad

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"


def rotation_center(p0, p1):
    """由轉動前後兩個位姿（Pose2D），推算「純旋轉」的轉軸位置。

    原理：p1 - c = R(Δyaw) (p0 - c) → (I - R) c = p1 - R p0。
    回傳 (cx, cy) 地圖座標；轉太少（< 5°）無法推算回傳 None。
    """
    th = wrap_rad(p1.yaw - p0.yaw)
    if abs(th) < math.radians(5):
        return None
    c, s = math.cos(th), math.sin(th)
    rx, ry = c * p0.x - s * p0.y, s * p0.x + c * p0.y
    bx, by = p1.x - rx, p1.y - ry
    a11, a12, a21, a22 = 1 - c, s, -s, 1 - c
    det = a11 * a22 - a12 * a21
    return (bx * a22 - a12 * by) / det, (a11 * by - a21 * bx) / det


def to_laser_frame(origin, point):
    """地圖座標的點 → 以 origin（laser 位姿）為原點的 (前方, 左方) 公尺。"""
    dx, dy = point[0] - origin.x, point[1] - origin.y
    c, s = math.cos(origin.yaw), math.sin(origin.yaw)
    return c * dx + s * dy, -s * dx + c * dy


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

    def clearance(self):
        """四周淨空：laser 量到的最近距離（全部方向）、各方向最近距離。"""
        scan = self.robot.get_lidar()
        sectors = {name: scan.sector_min(a - 30, a + 30)
                   for name, a in (("前", 0), ("左", 90), ("後", 180), ("右", -90))}
        return scan.nearest()[0], sectors

    def drive_distance(self, speed, distance, guard_m=0.4):
        """用 odom「位置」量距離前進 / 倒車（odom 位置是實際速度積分，可信），
        行進方向那一側 LiDAR 小於 guard_m 就提早停。回傳實際走的距離（odom）。"""
        scan = self.robot.get_lidar()
        start = scan.odom
        guard_sector = (-30, 30) if speed > 0 else (150, 210)
        travelled = 0.0
        deadline = time.monotonic() + abs(distance / speed) * 2 + 2
        try:
            while travelled < distance and time.monotonic() < deadline:
                if scan.sector_min(*guard_sector) < guard_m:
                    self.log.warning("%s方 %.2f m 內有障礙物，提早停在 %.2f m",
                                     "前" if speed > 0 else "後", guard_m, travelled)
                    break
                self.robot.drive(speed, 0.0)
                time.sleep(0.05)
                scan = self.robot.get_lidar()
                travelled = scan.odom.distance_to(start) if scan.odom and start else travelled
        finally:
            self.robot.stop()
        time.sleep(0.5)
        return travelled

    def check_turn(self, label, angular, angle_deg, margin_m):
        """轉 angle_deg 度（angular 正 = 左轉）。回傳結果 dict，跳過回傳 None。

        轉之前用車身形狀檢查淨空（不是 laser 四周最近距離）：轉軸在 laser 右方、離車身中心很遠，
        單看 laser 距離會把「其實可以轉」的方向也擋掉，或漏掉車頭 / 車尾會掃到的牆。
        """
        nearest, sectors = self.clearance()
        sector_text = "/".join(f"{v:.2f}" for v in sectors.values())
        geo = self.robot.cfg["geometry"]
        signed = math.radians(angle_deg) * (1 if angular > 0 else -1)
        ok, worst, _ = turn_clearance(self.robot.get_lidar(), geo, signed, margin_m)
        if not ok:
            self.record(label, f"轉向 {angular:+.2f} rad/s", SKIP,
                        f"轉 {math.degrees(signed):+.0f}° 途中車身離障礙物只剩 {worst:.2f} m < {margin_m:.2f} m"
                        f"（laser 前/左/後/右 {sector_text} m），跳過以免撞牆（可用 --pre-forward 往前移）",
                        {"sweep_min_m": worst, "margin_m": margin_m, "sectors_m": sectors})
            return None
        seconds = math.radians(angle_deg) / abs(angular)
        truth0, odom0 = self.pose()
        self.robot.drive_for(0.0, angular, seconds)
        time.sleep(0.5)
        truth1, odom1 = self.pose()
        expected = math.degrees(angular * seconds)
        dyaw = math.degrees(wrap_rad(truth1.yaw - truth0.yaw))
        odom_dyaw = math.degrees(wrap_rad(odom1.yaw - odom0.yaw)) if odom1 and odom0 else None
        center = rotation_center(truth0, truth1)
        pivot = to_laser_frame(truth0, center) if center else None
        data = {"command_radps": angular, "seconds": seconds, "expected_deg": expected,
                "truth_yaw_change_deg": dyaw, "odom_yaw_change_deg": odom_dyaw,
                "truth_ratio": dyaw / expected, "odom_minus_truth_deg": (odom_dyaw - dyaw) if odom_dyaw is not None else None,
                "laser_shift_m": truth1.distance_to(truth0),
                "pivot_in_laser_frame_m": {"forward": pivot[0], "left": pivot[1]} if pivot else None,
                "pivot_distance_m": math.hypot(*pivot) if pivot else None,
                "clearance_before_m": sectors, "nearest_before_m": nearest, "sweep_min_m": worst}
        same_sign = (dyaw > 0) == (expected > 0)
        ratio = data["truth_ratio"]
        if abs(dyaw) < 5:
            status, note = FAIL, "幾乎沒轉"
        elif not same_sign:
            status, note = FAIL, "方向相反！robot.py 的轉向符號要改"
        elif 0.8 <= ratio <= 1.2:
            status, note = PASS, ""
        else:
            status, note = WARN, "實際轉角跟指令差很多（可能碰撞，或轉速太快 / 太慢時物理跟不上）"
        odom_text = f"odom {odom_dyaw:+.1f}°（差 {odom_dyaw - dyaw:+.1f}°）" if odom_dyaw is not None else "odom 無"
        pivot_text = (f"推算轉軸在 laser 前方 {pivot[0]:+.2f} m、左方 {pivot[1]:+.2f} m（距離 {math.hypot(*pivot):.2f} m）"
                      if pivot else "轉太少，無法推算轉軸")
        self.record(label, f"轉向 {angular:+.2f} rad/s", status,
                    f"指令 {expected:+.1f}°，真實 {dyaw:+.1f}°（{ratio * 100:.0f}%），{odom_text}；"
                    f"laser 位移 {data['laser_shift_m']:.3f} m；{pivot_text}" + (f"。{note}" if note else ""),
                    data)
        return data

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
    parser.add_argument("--pre-forward", type=float, default=0.0,
                        help="前進測試後再往前走幾公尺才測轉向（預設 0；起點貼牆建議 0.3～0.5）")
    parser.add_argument("--turn-rates", type=float, nargs="+", default=[0.25, 0.5, 1.0],
                        help="轉向測試角速度 rad/s（預設 0.25 0.5 1.0），每個都左轉再右轉")
    parser.add_argument("--turn-angle", type=float, default=45.0, help="每次轉幾度（預設 45）")
    parser.add_argument("--clearance", type=float, default=None,
                        help="轉向途中車身離障礙物至少幾公尺（預設 config monitors.turn_clear_margin_m）")
    parser.add_argument("--wait", type=float, default=None, help="等 Unity 連線秒數（預設看設定檔）")
    args = parser.parse_args()
    if any(r <= 0 for r in args.turn_rates) or args.turn_angle <= 0:
        raise SystemExit("--turn-rates 和 --turn-angle 必須 > 0")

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
                forward_total = 2.0 * args.speed     # check_forward 走的距離（指令值）
                if args.pre_forward > 0:
                    moved = checker.drive_distance(args.speed, args.pre_forward)
                    forward_total += moved
                    checker.log.info("--pre-forward：再往前走了 %.2f m（odom）", moved)
                # 5. 三種轉速，每種左轉再右轉（轉回原本朝向）
                margin = (args.clearance if args.clearance is not None
                          else float(robot.cfg.get("monitors", {}).get("turn_clear_margin_m", 0.05)))
                results = []
                for i, rate in enumerate(args.turn_rates, start=1):
                    for side, sign in (("L", +1), ("R", -1)):
                        r = checker.check_turn(f"5{chr(96 + i)}{side}", sign * rate, args.turn_angle,
                                               margin)
                        if r:
                            results.append(r)
                if results:
                    ratios = [r["truth_ratio"] for r in results]
                    gaps = [abs(r["odom_minus_truth_deg"]) for r in results if r["odom_minus_truth_deg"] is not None]
                    pivots = [r["pivot_in_laser_frame_m"] for r in results if r["pivot_in_laser_frame_m"]]
                    text = (f"{len(results)} 次轉向，真實/指令 {min(ratios) * 100:.0f}%～{max(ratios) * 100:.0f}%，"
                            f"odom 與真實 yaw 最大差 {max(gaps) if gaps else float('nan'):.1f}°")
                    if pivots:
                        fwd = statistics.mean(p["forward"] for p in pivots)
                        left = statistics.mean(p["left"] for p in pivots)
                        text += f"；平均轉軸在 laser 前方 {fwd:+.2f} m、左方 {left:+.2f} m"
                    ok = all(0.8 <= r <= 1.2 for r in ratios)
                    checker.record("5", "轉向總結", PASS if ok else WARN, text,
                                   {"ratios": ratios, "odom_minus_truth_deg": gaps, "pivots": pivots})
                else:
                    checker.record("5", "轉向總結", SKIP, "全部因為淨空不足跳過")
                checker.check_stopped()
                # 7. 回到起點附近：倒車回去（用 odom 距離，後方有障礙會提早停）
                checker.drive_distance(-args.speed, forward_total)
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
