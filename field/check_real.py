"""現場檢查：依序檢查 相機 → LiDAR → 輪子（低速前進 0.5 秒）→ 手臂（先送目前角度，再小幅移動）。

執行（在專案根目錄）：
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/field/check_real.py --ip 192.168.x.x
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/field/check_real.py --dry-run --force-arm   # 只看訊息格式
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/field/check_real.py --backend sim           # Unity 模擬器

每一個會讓機器動的步驟前都會等你按 Enter（s = 跳過，q = 結束）。
結果印在最後，也存成 logs/<時間>_check_real/summary.json。
"""

from __future__ import annotations

import math
import time

from common import UserQuit, ask, ask_yes_no, current_arm_pose, make_parser, open_robot

from robot import ArmLimitError, ArmSafetyError, NotConnectedError


class Checker:
    def __init__(self, robot, args):
        self.robot = robot
        self.args = args
        self.log = robot.log
        self.results = []          # [(編號, 名稱, 狀態, 說明)]

    def record(self, name, status, message, data=None):
        self.results.append({"name": name, "status": status, "message": message, "data": data or {}})
        self.log.info("【%s】%s — %s", name, status, message)

    def step(self, message):
        answer = ask(self.args, message)
        if answer == "quit":
            raise UserQuit()
        return answer == "go"

    # ---------- 1. 相機 ----------
    def check_camera(self, count=3):
        sizes, latencies, failures = set(), [], 0
        for _ in range(count):
            start = time.monotonic()
            try:
                self.robot.get_image()
                latencies.append(time.monotonic() - start)
                sizes.add(self.robot.last_image_size)
            except (TimeoutError, ValueError, NotConnectedError) as error:
                failures += 1
                self.log.error("相機失敗：%s", error)
        if not latencies:
            self.record("相機", "FAIL", f"{count} 張全部失敗")
            return
        mean = sum(latencies) / len(latencies)
        status = "PASS" if failures == 0 else "WARN"
        self.record("相機", status, f"{len(latencies)}/{count} 張成功，尺寸 {sizes}，平均 {mean:.2f} 秒；"
                    "請打開 images/ 確認畫面方向（是不是夾爪那一側）",
                    {"sizes": [list(s) if s else None for s in sizes], "latency_mean_s": mean, "failures": failures})

    # ---------- 2. LiDAR ----------
    def check_lidar(self, count=3):
        scans, failures = [], 0
        for _ in range(count):
            try:
                scans.append(self.robot.get_lidar())
            except (TimeoutError, ValueError, NotConnectedError) as error:
                failures += 1
                self.log.error("LiDAR 失敗：%s", error)
        if not scans:
            self.record("LiDAR", "FAIL", f"{count} 次全部失敗")
            return
        scan = scans[-1]
        hits = len(scan.valid_indices())
        sectors = {name: scan.sector_min(a - 15, a + 15)
                   for name, a in (("前", 0), ("左", 90), ("後", 180), ("右", -90))}
        text = " / ".join(f"{k} {v:.2f}" for k, v in sectors.items())
        status = "PASS" if failures == 0 and hits > 0 else "WARN"
        self.record("LiDAR", status, f"{len(scan.ranges)} 條射線，命中 {hits}，範圍 {scan.min_range}~{scan.max_range} m；"
                    f"最近距離（m）{text}。請拿東西擋在夾爪前方，確認「前」的距離會變",
                    {"rays": len(scan.ranges), "hits": hits, "sectors": sectors, "failures": failures})

    # ---------- 3. 輪子 ----------
    def front_distance(self):
        try:
            return self.robot.get_lidar().front_distance()
        except (TimeoutError, ValueError, NotConnectedError):
            return math.nan

    def check_wheels(self):
        speed, seconds = self.args.speed, 0.5
        if not self.step(f"輪子測試：以 {speed} m/s 前進 {seconds} 秒（約 {speed * seconds * 100:.0f} cm）。"
                         "請確認車子前方（夾爪方向）淨空、有人可以隨時按 Ctrl+C"):
            self.record("輪子", "SKIP", "使用者跳過")
            return
        before_front = self.front_distance()
        before_odom = self.robot.last_scan.odom if self.robot.last_scan else None
        try:
            self.robot.drive_for(speed, 0.0, seconds)
        except NotConnectedError as error:
            self.record("輪子", "FAIL", f"送不出去：{error}")
            return
        time.sleep(0.5)
        after_front = self.front_distance()
        after_odom = self.robot.last_scan.odom if self.robot.last_scan else None
        data = {"speed_mps": speed, "seconds": seconds, "front_before_m": before_front, "front_after_m": after_front}
        moved = before_front - after_front if math.isfinite(before_front) and math.isfinite(after_front) else None
        text = f"已送出前進指令；LiDAR 前方距離 {before_front:.2f} → {after_front:.2f} m"
        if moved is not None:
            text += f"（變近 {moved * 100:.1f} cm，預期約 {speed * seconds * 100:.0f} cm；前方沒有牆時不準）"
        if before_odom and after_odom:
            data["odom_moved_m"] = after_odom.distance_to(before_odom)
            text += f"；odom 移動 {data['odom_moved_m'] * 100:.1f} cm"
        moved_ok = ask_yes_no(self.args, "車子有往「夾爪 / 相機」方向前進嗎？")
        data["user_says_forward"] = moved_ok
        self.record("輪子", "PASS" if moved_ok else "FAIL",
                    text + ("" if moved_ok else "。使用者回報方向不對 → real.yaml 的 drive.linear_sign 可能要改 -1"), data)

    # ---------- 4. 手臂 ----------
    def check_arm(self):
        robot = self.robot
        if robot.backend.name == "real":
            raw = robot.read_joint_states_raw(timeout=2.0)
            if raw is None:
                self.log.warning("讀不到 /joint_states")
            else:
                self.log.info("/joint_states 原始值（應該是 rad，數值大約 0.5~4.2）：%s",
                              {k: round(v, 4) for k, v in raw.items()})
        current = current_arm_pose(robot)
        if current is None:
            self.record("手臂", "SKIP", "讀不到目前角度（/joint_states），無法安全地先送「目前角度」→ 跳過手臂測試")
            return
        self.log.info("目前手臂角度（度）axis1=%.1f axis2=%.1f gripper=%.1f", *current)

        # 第一步：送「目前角度」—— 手臂應該完全不動
        if not self.step(f"手臂測試第 1 步：送出「目前角度」{[round(v, 1) for v in current]}°，手臂應該「完全不動」。"
                         "請在旁邊看著，有異狀立刻按 Ctrl+C"):
            self.record("手臂", "SKIP", "使用者跳過")
            return
        try:
            first = robot.set_arm(*current)
        except (ArmLimitError, ArmSafetyError, NotConnectedError) as error:
            self.record("手臂", "FAIL", f"送「目前角度」被拒絕或失敗：{error}")
            return
        if not ask_yes_no(self.args, "手臂剛剛有保持不動嗎？"):
            self.record("手臂", "FAIL", "送出目前角度時手臂動了 → 角度定義 / 單位可能不對，停止手臂測試",
                        {"current": current, "after": first.after})
            return

        # 第二步：axis1 小幅移動再回來（不動夾爪）
        delta = self.args.arm_delta
        low, high = robot.arm_limits()["axis1"]
        target = current[0] + delta if current[0] + delta <= high else current[0] - delta
        if not low <= target <= high:
            self.record("手臂", "WARN", f"axis1 目前 {current[0]:.1f}°，±{delta}° 都會超出安全範圍，不做小幅移動")
            return
        if not self.step(f"手臂測試第 2 步：axis1 從 {current[0]:.1f}° 移到 {target:.1f}°（只動 {delta}°，"
                         "夾爪不動），再移回來"):
            self.record("手臂", "PASS", "送目前角度正常（小幅移動被跳過）", {"current": current})
            return
        try:
            moved = robot.set_arm(target, current[1], current[2])
            back = robot.set_arm(*current)
        except (ArmLimitError, ArmSafetyError, NotConnectedError) as error:
            self.record("手臂", "FAIL", f"小幅移動失敗：{error}")
            return
        err = moved.max_error()
        ok = ask_yes_no(self.args, f"axis1 有動約 {delta}° 然後回到原位嗎？")
        text = f"小幅移動 {delta}°" + (f"，joint_states 量到的最大誤差 {err:.1f}°" if err is not None else "（沒有 joint_states 回報）")
        self.record("手臂", "PASS" if ok else "FAIL",
                    text + ("" if ok else "。使用者回報不正常"),
                    {"current": current, "target_axis1": target, "moved_after": moved.after,
                     "back_after": back.after, "max_error_deg": err})

    # ---------- 總結 ----------
    def summary(self):
        lines = ["", "=" * 70, "check_real 結果", "=" * 70]
        for r in self.results:
            lines.append(f"[{r['status']:4}] {r['name']}：{r['message']}")
        counts = {s: sum(1 for r in self.results if r["status"] == s) for s in ("PASS", "WARN", "FAIL", "SKIP")}
        lines += ["=" * 70, "  ".join(f"{k} {v}" for k, v in counts.items()), f"詳細資料：{self.robot.run_dir}"]
        text = "\n".join(lines)
        print(text)
        (self.robot.run_dir / "summary.txt").write_text(text + "\n", encoding="utf-8")
        self.robot.save_json("summary.json", self.results)


def main():
    parser = make_parser("現場檢查：相機、LiDAR、輪子、手臂")
    parser.add_argument("--speed", type=float, default=0.1, help="輪子測試速度 m/s（預設 0.1）")
    parser.add_argument("--arm-delta", type=float, default=5.0, help="手臂小幅移動角度（度，預設 5）")
    parser.add_argument("--skip", nargs="*", default=[], choices=["camera", "lidar", "wheels", "arm"],
                        help="跳過某些項目，例如 --skip wheels arm")
    args = parser.parse_args()

    with open_robot(args, "check_real") as robot:
        checker = Checker(robot, args)
        try:
            robot.wait_ready(timeout=args.wait)
            for name, func in (("camera", checker.check_camera), ("lidar", checker.check_lidar),
                               ("wheels", checker.check_wheels), ("arm", checker.check_arm)):
                if name in args.skip:
                    checker.record(name, "SKIP", "--skip")
                    continue
                func()
        except UserQuit:
            robot.log.warning("使用者按 q 結束")
        except NotConnectedError as error:
            checker.record("連線", "FAIL", str(error))
        except KeyboardInterrupt:
            robot.log.warning("Ctrl+C → 停車並結束")
        finally:
            robot.stop()
            checker.summary()


if __name__ == "__main__":
    main()
