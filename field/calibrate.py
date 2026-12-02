"""現場校正：輪子（前進 1 秒、原地左轉 1 秒、右轉 1 秒）＋ 手臂（從目前角度小步移動，找安全範圍）。

每一步之前都會等你確認，做完請用捲尺 / 量角器量測並輸入結果，
最後存成 logs/<時間>_calibrate/calibration.json，並印出建議的設定值與手臂安全範圍。

執行（在專案根目錄）：
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/field/calibrate.py --ip 192.168.x.x
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/field/calibrate.py --ip 192.168.x.x --skip-drive --arm-step 5
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/field/calibrate.py --backend sim

量測方式：
- 前進：量「車子實際走了幾公分」。往夾爪 / 相機方向是正，往反方向是負。
- 轉向：量「車頭轉了幾度」。從上往下看逆時針（往左）是正，順時針（往右）是負。
  建議在地上貼膠帶標出車身的初始方向。

手臂校正（預設：小步模式）：
- 從 /joint_states 讀目前角度，先送一次「目前角度」（應該不動）。
- 每次只動一個關節、每步 --arm-step 度（預設 10），先往「角度變大」方向，再往「變小」方向。
- 每一步前問你：Enter = 走這一步、d = 換方向、s = 換下一個關節、q = 結束。
- 每一步後問你：安全（Enter / y）還是碰到東西（n）。碰到東西會立刻退回上一個安全角度，這個方向就停止。
- 夾爪預設只在 200~240° 之間測試（--gripper-min），不會比目前角度更接近 168°。
- 所有角度仍然受 real.yaml 的 limits 限制（超出就不走）。
- 固定姿勢模式改成 --poses 選項，預設不執行。
"""

from __future__ import annotations

import datetime as dt
import json
import math
import time

from common import (UserQuit, _input, ask, ask_number, ask_text, ask_yes_no, current_arm_pose,
                    make_parser, open_robot)

from robot import ArmLimitError, ArmSafetyError, NotConnectedError

JOINTS = ("axis1", "axis2", "gripper")      # 順序 = set_arm 的參數順序

# --poses（不加值）時使用的固定姿勢（度）[axis1, axis2, gripper]
# 實機：絕對角度。第一個是手冊第 26 頁範例 [1.0, 1.0, 3.0] rad = 57.3°/57.3°/171.9°。
#       ⚠ 其他姿勢只確認在 limits 內，沒確認會不會撞到車身 / 地板 → 建議先用小步模式找安全範圍。
REAL_POSES = [
    ("手冊範例 [1.0, 1.0, 3.0] rad", [57.3, 57.3, 171.9]),
    ("axis1 = 90°", [90.0, 57.3, 171.9]),
    ("axis2 = 90°", [90.0, 90.0, 171.9]),
    ("夾爪全開 240°", [90.0, 90.0, 240.0]),
    ("夾爪 200°", [90.0, 90.0, 200.0]),
]
# 模擬器：相對模型匯入姿勢的偏移，預設 30/150/50。
SIM_POSES = [
    ("預設姿勢", [30.0, 150.0, 50.0]),
    ("axis1 +30", [60.0, 150.0, 50.0]),
    ("axis2 -30", [30.0, 120.0, 50.0]),
    ("夾爪 0", [30.0, 150.0, 0.0]),
]


def parse_poses(text):
    """--poses "57.3,57.3,171.9;90,90,200" → [(名稱, [a1, a2, g]), ...]"""
    poses = []
    for i, part in enumerate(p for p in text.split(";") if p.strip()):
        values = [float(v) for v in part.split(",")]
        if len(values) != 3:
            raise SystemExit(f"--poses 每組要 3 個數字（axis1,axis2,gripper）：{part}")
        poses.append((f"自訂 {i + 1}", values))
    return poses


class Calibrator:
    def __init__(self, robot, args):
        self.robot = robot
        self.args = args
        self.log = robot.log
        self.data = {"time": dt.datetime.now().isoformat(timespec="seconds"),
                     "backend": robot.backend.name, "dry_run": args.dry_run,
                     "config": {"drive": dict(robot.cfg["drive"]),
                                "arm_limits": robot.cfg["arm"]["limits"],
                                "arm_move_seconds": robot.cfg["arm"].get("move_seconds"),
                                "arm_step_deg": args.arm_step, "gripper_min_deg": args.gripper_min},
                     "drive": [], "arm_steps": [], "arm_safe_ranges": {}, "arm_poses": [],
                     "suggestions": []}

    def save(self):
        self.robot.save_json("calibration.json", self.data)       # 每一步都先存，避免中途斷掉

    def step(self, message):
        return ask(self.args, message) == "go"

    def snapshot(self):
        """量測前後用 LiDAR 拍一張「快照」（前方距離、odom），失敗就回傳空值。"""
        try:
            scan = self.robot.get_lidar()
            odom = scan.odom
            return {"front_m": scan.front_distance(),
                    "odom": None if odom is None else {"x": odom.x, "y": odom.y, "yaw_deg": odom.yaw_deg}}
        except (TimeoutError, ValueError, NotConnectedError) as error:
            self.log.warning("LiDAR 快照失敗：%s", error)
            return {"front_m": None, "odom": None}

    # =========================== 輪子 ===========================
    def drive_step(self, name, linear, angular, seconds, measure_unit, measure_prompt):
        what = (f"前進 {linear} m/s" if linear else f"原地{'左' if angular > 0 else '右'}轉 {abs(angular)} rad/s")
        if not self.step(f"【{name}】{what} × {seconds} 秒。請標記車子目前位置 / 方向，確認周圍淨空"):
            self.data["drive"].append({"name": name, "skipped": True})
            return
        before = self.snapshot()
        start = time.monotonic()
        self.robot.drive_for(linear, angular, seconds)
        elapsed = time.monotonic() - start
        time.sleep(0.5)
        after = self.snapshot()
        measured = ask_number(self.args, measure_prompt, measure_unit)
        note = ask_text(self.args, "備註（例如打滑、偏向一邊）")
        entry = {"name": name, "linear_mps": linear, "angular_radps": angular, "seconds": seconds,
                 "elapsed_s": elapsed, "measured": measured, "measured_unit": measure_unit, "note": note,
                 "lidar_before": before, "lidar_after": after}
        if before["odom"] and after["odom"]:
            dx = after["odom"]["x"] - before["odom"]["x"]
            dy = after["odom"]["y"] - before["odom"]["y"]
            entry["odom_distance_cm"] = math.hypot(dx, dy) * 100
            dyaw = (after["odom"]["yaw_deg"] - before["odom"]["yaw_deg"] + 180) % 360 - 180
            entry["odom_yaw_deg"] = dyaw
        if measured is not None:
            if linear:
                expected = linear * seconds * 100
                entry["expected_cm"] = expected
                entry["ratio"] = measured / expected
                self.log.info("前進：指令 %.1f cm，量到 %.1f cm（比例 %.2f）", expected, measured, entry["ratio"])
            else:
                expected = math.degrees(angular * seconds)
                entry["expected_deg"] = expected
                entry["ratio"] = measured / expected
                self.log.info("轉向：指令 %.1f°，量到 %.1f°（比例 %.2f）", expected, measured, entry["ratio"])
        self.data["drive"].append(entry)
        self.save()

    # =========================== 手臂：共用 ===========================
    def read_start_pose(self):
        """讀目前角度（實機用 /joint_states），並印出原始值。"""
        robot = self.robot
        if robot.backend.name == "real":
            raw = robot.read_joint_states_raw(timeout=2.0)
            self.data["joint_states_raw_at_start"] = raw
            if raw is None:
                self.log.warning("讀不到 /joint_states")
            else:
                self.log.info("/joint_states 原始值（應該是 rad）：%s", {k: round(v, 4) for k, v in raw.items()})
        current = current_arm_pose(robot)
        self.data["arm_start_pose_deg"] = current
        if current is not None:
            self.log.info("目前手臂角度（度）axis1=%.1f axis2=%.1f gripper=%.1f", *current)
        return current

    def send_pose(self, pose):
        """送一個姿勢；被拒絕 / 失敗回傳 (None, 錯誤訊息)。"""
        try:
            return self.robot.set_arm(*pose), None
        except (ArmLimitError, ArmSafetyError, NotConnectedError) as error:
            self.log.error("手臂指令失敗：%s", error)
            return None, str(error)

    def send_current_first(self, current):
        """先送「目前角度」（應該完全不動），確認角度定義沒問題。回傳 True = 可以繼續。"""
        if not self.step(f"【手臂 0】送出目前角度 {[round(v, 1) for v in current]}°，手臂應該完全不動"):
            self.log.warning("跳過「送目前角度」→ 不做手臂校正（這一步是安全確認）")
            return False
        result, error = self.send_pose(current)
        if result is None:
            self.data["arm_steps"].append({"joint": "all", "target_deg": current, "result": "error", "error": error})
            self.save()
            return False
        still = ask_yes_no(self.args, "手臂剛剛有保持不動嗎？")
        self.data["arm_steps"].append({"joint": "all", "target_deg": current,
                                       "result": "still" if still else "moved",
                                       "joint_states_after_deg": result.after})
        self.save()
        if not still:
            self.log.error("送出目前角度時手臂動了 → 角度定義 / 單位可能不對，停止手臂校正")
        return still

    # =========================== 手臂：小步模式（預設） ===========================
    def test_window(self, joint, start):
        """這個關節可以測試的角度範圍 [low, high]（度）。

        一律在 real.yaml limits 內；夾爪（實機）另外限制在 gripper_min（預設 200）~ 上限，
        但如果目前角度已經低於 gripper_min，下限就用目前角度（不會比現在更接近 168°）。
        """
        low, high = self.robot.arm_limits()[joint]
        if joint == "gripper" and self.robot.backend.name == "real":
            low = max(low, min(self.args.gripper_min, start))
        return low, high

    def ask_step(self, message):
        """小步模式的提問：回傳 'go' / 'dir'（換方向）/ 'next'（換下一個關節）；q 丟 UserQuit。"""
        if self.args.no_prompt:
            print(f"\n>>> {message}  [--no-prompt：自動繼續]")
            return "go"
        while True:
            answer = _input(f"\n>>> {message}\n    [Enter = 走這一步 / d = 換方向 / s = 換下一個關節 / q = 結束] ").lower()
            if answer in ("", "y", "go"):
                return "go"
            if answer == "d":
                return "dir"
            if answer == "s":
                return "next"
            if answer == "q":
                raise UserQuit()
            print("    請按 Enter、d、s 或 q")

    def calibrate_joint(self, index, pose):
        """單一關節：從目前角度往 + 方向、再往 - 方向小步移動。pose 會被更新成「目前實際送出的姿勢」。

        回傳這個關節的安全範圍紀錄。
        """
        joint = JOINTS[index]
        start = pose[index]
        low, high = self.test_window(joint, start)
        step = abs(self.args.arm_step)
        record = {"start_deg": start, "test_window_deg": [low, high], "step_deg": step,
                  "safe_min_deg": start, "safe_max_deg": start,
                  "max_end": "未測", "min_end": "未測"}
        self.log.info("===== 關節 %s：目前 %.1f°，測試範圍 [%.1f, %.1f]°，每步 %.1f° =====",
                      joint, start, low, high, step)
        skip_joint = False
        for sign, end_key, safe_key, label in ((+1, "max_end", "safe_max_deg", "變大"),
                                               (-1, "min_end", "safe_min_deg", "變小")):
            if skip_joint:
                record[end_key] = "使用者換下一個關節，未測"
                continue
            last_safe = start
            while True:
                target = round(last_safe + sign * step, 3)
                if not low <= target <= high:
                    # 最後一步不足 step 時，走到邊界為止
                    edge = high if sign > 0 else low
                    # 邊界要在「這個方向」上才走過去（目前角度本來就在範圍外時，不能反方向跳）
                    if (edge - last_safe) * sign > 1e-6:
                        target = edge
                    else:
                        record[end_key] = f"到達測試範圍邊界 {edge:.1f}°"
                        break
                answer = self.ask_step(f"【{joint} 往{label}】{last_safe:.1f}° → {target:.1f}°"
                                       f"（其他關節不動：{[round(v, 1) for v in pose]}）")
                if answer == "dir":
                    record[end_key] = f"使用者換方向（停在 {last_safe:.1f}°）"
                    break
                if answer == "next":
                    record[end_key] = f"使用者換下一個關節（停在 {last_safe:.1f}°）"
                    skip_joint = True
                    break
                new_pose = list(pose)
                new_pose[index] = target
                result, error = self.send_pose(new_pose)
                entry = {"joint": joint, "direction": label, "from_deg": last_safe, "target_deg": target}
                if result is None:
                    entry.update(result="error", error=error)
                    self.data["arm_steps"].append(entry)
                    self.save()
                    record[end_key] = f"指令被拒絕 / 失敗：{error}"
                    break
                safe = ask_yes_no(self.args, f"{joint} = {target:.1f}° 安全嗎？（y = 安全，n = 碰到東西 / 太勉強）")
                note = "" if safe else ask_text(self.args, "碰到什麼？")
                entry.update(result="safe" if safe else "contact", note=note,
                             joint_states_after_deg=result.after, max_error_deg=result.max_error())
                self.data["arm_steps"].append(entry)
                pose[index] = target
                if safe:
                    last_safe = target
                    record[safe_key] = target
                    self.save()
                    continue
                # 碰到東西：立刻退回上一個安全角度
                record[end_key] = f"{target:.1f}° 碰到東西（{note}）"
                self.log.warning("%s = %.1f° 碰到東西 → 退回 %.1f°", joint, target, last_safe)
                back = list(pose)
                back[index] = last_safe
                if self.send_pose(back)[0] is not None:
                    pose[index] = last_safe
                self.save()
                break
            # 換方向前，先回到起始角度
            if pose[index] != start:
                self.log.info("%s 回到起始角度 %.1f°", joint, start)
                back = list(pose)
                back[index] = start
                if self.send_pose(back)[0] is not None:
                    pose[index] = start
        self.log.info("關節 %s 建議安全範圍：[%.1f, %.1f]°（往大：%s；往小：%s）", joint,
                      record["safe_min_deg"], record["safe_max_deg"], record["max_end"], record["min_end"])
        return record

    def arm_steps(self):
        current = self.read_start_pose()
        if current is None:
            self.log.error("讀不到目前角度 → 小步模式無法執行（需要 /joint_states）。"
                           "可以改用 --poses 固定姿勢模式（加 --force-arm，風險自負）")
            self.data["arm_safe_ranges"] = {"error": "讀不到目前角度"}
            return
        if not self.send_current_first(current):
            return
        pose = list(current)
        for index, joint in enumerate(JOINTS):
            if joint in self.args.arm_joints:
                self.data["arm_safe_ranges"][joint] = self.calibrate_joint(index, pose)
                self.save()
        self.print_safe_ranges()

    def print_safe_ranges(self):
        ranges = {k: v for k, v in self.data["arm_safe_ranges"].items() if isinstance(v, dict)}
        if not ranges:
            return
        lines = ["", "手臂建議安全範圍（度；只包含實際測過且回答「安全」的角度，仍受 real.yaml limits 限制）："]
        for joint, r in ranges.items():
            lines.append(f"  {joint:8} [{r['safe_min_deg']:.1f}, {r['safe_max_deg']:.1f}]   "
                         f"往大：{r['max_end']}；往小：{r['min_end']}")
        lines.append("  → 確認後可以把這些範圍寫進 real.yaml 的 arm.limits（只能縮小，不要超過手冊）")
        print("\n".join(lines))

    # =========================== 手臂：固定姿勢模式（--poses） ===========================
    def arm_poses(self):
        robot = self.robot
        current = self.read_start_pose()
        if self.args.poses == "default":
            poses = REAL_POSES if robot.backend.name == "real" else SIM_POSES
        else:
            poses = parse_poses(self.args.poses)
        if current is not None:
            if not self.send_current_first(current):
                return
        elif not self.args.force_arm:
            self.log.error("讀不到目前角度也沒有 --force-arm → 不做手臂校正")
            return
        self.log.warning("固定姿勢模式：會直接移到每個姿勢，途中可能掃到車身 / 地板，請小心")
        for i, (name, pose) in enumerate(poses, start=1):
            if not self.step(f"【姿勢 {i}】{name}：移到 {pose}°（axis1, axis2, gripper）"):
                self.data["arm_poses"].append({"name": name, "pose_deg": pose, "skipped": True})
                continue
            result, error = self.send_pose(pose)
            if result is None:
                self.data["arm_poses"].append({"name": name, "pose_deg": pose, "error": error})
                self.save()
                return
            self.data["arm_poses"].append({"name": name, "pose_deg": pose, "joint_states_after_deg": result.after,
                                           "max_error_deg": result.max_error(),
                                           "observed": ask_text(self.args, f"「{name}」實際看起來怎樣")})
            self.save()
        if current is not None and self.step(f"手臂回到一開始的角度 {[round(v, 1) for v in current]}°"):
            self.send_pose(current)

    # =========================== 建議 ===========================
    def suggestions(self):
        tips = self.data["suggestions"]
        drive = {d["name"]: d for d in self.data["drive"] if not d.get("skipped")}
        fwd = drive.get("前進")
        if fwd and fwd.get("measured") is not None:
            if fwd["measured"] < 0:
                tips.append("前進量到負值（往反方向走）→ real.yaml 的 drive.linear_sign 改成 -1")
            elif abs(fwd["ratio"] - 1) > 0.2:
                tips.append(f"前進距離只有指令的 {fwd['ratio']:.0%}，速度換算可能要調整（或地面打滑）")
        left = drive.get("左轉")
        if left and left.get("measured") is not None:
            if left["measured"] < 0:
                tips.append("左轉指令卻往右轉 → real.yaml 的 drive.angular_sign 改成 -1")
            elif abs(left["ratio"] - 1) > 0.2:
                tips.append(f"轉向角度只有指令的 {left['ratio']:.0%}，角速度換算可能要調整")
        right = drive.get("右轉")
        if left and right and left.get("measured") is not None and right.get("measured") is not None:
            tips.append(f"左轉 {left['measured']:.1f}°、右轉 {right['measured']:.1f}°（兩者大小應該接近、正負相反）")
        for joint, r in self.data["arm_safe_ranges"].items():
            if isinstance(r, dict):
                tips.append(f"手臂 {joint} 實測安全範圍 [{r['safe_min_deg']:.1f}, {r['safe_max_deg']:.1f}]°")
        if not tips:
            tips.append("沒有自動建議（沒輸入量測值或都在 ±20% 內）")
        for tip in tips:
            self.log.info("建議：%s", tip)


def main():
    parser = make_parser("現場校正：輪子速度 / 轉向方向、手臂安全範圍")
    parser.add_argument("--speed", type=float, default=0.1, help="前進速度 m/s（預設 0.1，1 秒約 10 cm）")
    parser.add_argument("--turn", type=float, default=0.5, help="轉向角速度 rad/s（預設 0.5，1 秒約 29°）")
    parser.add_argument("--seconds", type=float, default=1.0, help="每個輪子動作的秒數（預設 1）")
    parser.add_argument("--arm-step", type=float, default=10.0, help="手臂小步模式每步幾度（預設 10）")
    parser.add_argument("--gripper-min", type=float, default=200.0,
                        help="夾爪測試下限（度，預設 200；不會低於 real.yaml 的 limits）")
    parser.add_argument("--arm-joints", nargs="+", default=list(JOINTS), choices=list(JOINTS),
                        help="小步模式要測哪些關節（預設全部，例如 --arm-joints axis1）")
    parser.add_argument("--poses", nargs="?", const="default", default=None,
                        help='改用固定姿勢模式（預設不執行）。只寫 --poses = 內建姿勢；'
                             '或自訂 "a1,a2,g;a1,a2,g"，例如 "57.3,57.3,171.9;90,90,200"')
    parser.add_argument("--skip-drive", action="store_true", help="不做輪子校正")
    parser.add_argument("--skip-arm", action="store_true", help="不做手臂校正")
    args = parser.parse_args()
    if args.arm_step <= 0:
        raise SystemExit("--arm-step 必須 > 0")

    with open_robot(args, "calibrate") as robot:
        cal = Calibrator(robot, args)
        try:
            robot.wait_ready(timeout=args.wait)
            if not args.skip_drive:
                cal.drive_step("前進", args.speed, 0.0, args.seconds, "cm",
                               "車子實際前進幾公分？往夾爪 / 相機方向為正")
                cal.drive_step("左轉", 0.0, args.turn, args.seconds, "度",
                               "車頭實際轉了幾度？逆時針（往左）為正")
                cal.drive_step("右轉", 0.0, -args.turn, args.seconds, "度",
                               "車頭實際轉了幾度？逆時針（往左）為正，所以右轉應該是負的")
            if not args.skip_arm:
                if args.poses:
                    cal.arm_poses()
                else:
                    cal.arm_steps()
        except UserQuit:
            robot.log.warning("使用者按 q 結束")
            cal.print_safe_ranges()
        except KeyboardInterrupt:
            robot.log.warning("Ctrl+C → 停車並結束")
        except NotConnectedError as error:
            robot.log.error("連線問題：%s", error)
        finally:
            robot.stop()
            cal.suggestions()
            path = robot.save_json("calibration.json", cal.data)
            print(f"\n校正結果已存到：{path}")
            print(json.dumps(cal.data["suggestions"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
