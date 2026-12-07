"""任務 3：導航到後門 → 相機辨識門把 → 夾爪往下壓門把 → 推開門（Task2_3_BridgeDoor）。

場地 / 門把：
  - 門在 −x 那面高牆上（地圖 x −2.143）。門把：左邊一根直桿（轉軸），橫桿往右伸、末端圓球，全部是金色。
  - 找門把用「顏色」（HSV 金色，find_gold_handle）：停在門前 0.85 m 時 COCO YOLO 的 sports ball
    連續好幾次都認不出來（圓球只有約 20 px），金色在灰門板上很好分（2026-12-05 三次 log 都找得到）。
  - 參考：CastleScore.cs（只讀）的開門標準。⚠ 這個計分只在 LivingRoom / RandomizedRacing 的 FinalProject 模式執行，
    Task2_3_BridgeDoor 場景沒有計分面板（Editor.log 也沒有 [FP T3]）；作業是交錄影，看畫面門有沒有被推開。
      todo_3_1：車頭離門的標記點 < 0.45 m 連續 5 秒（或門角 > 20°）
      todo_3_2：門的轉角 > 20°
      todo_3_3：門的轉角 > 65°

開門方法（2026-12-05 23:51 arm_console 手動成功，logs/20261205_234521_arm_console）：
  停在門前 0.85 m（圓球在 laser 右方 8.9 cm）→ 往前 0.40 m → 原地往右轉 25°（繞右側轉軸）
  → 夾爪合起來，從門把上方往下壓（axis1 57 → 85，手臂停在約 74 = 壓到門把）→ 壓著往前推約 0.2 m → 門往外開。
  - 夾住門把往下壓會滑掉（夾爪沿圓弧往車子退）；從上面壓才穩。

路線（起點座標系的參數，不寫死地圖座標；見 config/tasks.yaml tasks.task3）：
  1. out：從起點直走 out_m（沿上牆，走到橋和骰子 A 中間的走道口）
  2. turn_lane：繞 laser 左轉 90°
  3. lane：往左開到 lane_left_m（門前那條線，在骰子 A、B 中間）
  4. turn_door：繞 laser 右轉 90° → 面向門牆
  5. to_door：沿線開到離門牆 look_wall_m；用 LiDAR 擬合門牆修正朝向（門牆是絕對參考）
  6. find_handle：顏色找門把圓球 → 圓球在 laser 左右哪裡
  7. approach_handle：修左右（讓圓球在 laser 右方 handle_ref_left_m，跟手動成功時一樣），開到離門牆 pre_turn_wall_m，
     再用 LiDAR 看門縫（鉸鏈那側）把左右對準到 gap_ref_m（相機粗調、LiDAR 細調）
  8. aim：往右轉 press_turn_deg，用門牆（LiDAR）修角度；先退開舉手臂，再往前到 press_perp_m（夾爪從門把上方過去）
  9. press：手臂照 press_arm 一步步往下壓，壓到門把（手臂被擋住）就壓著往前推一小段，LiDAR 量門的角度 ≥ door_open_min_deg
     = 門開了；夾爪滑掉 / 都沒開 → 換 press_variants 的距離再試
 10. open_wide：繼續往前推，讓門轉更多（參考 CastleScore：> 65°）
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path

from core import motion
from core.perception import wall_distance
from core.result import Fail, StepResult
from core.task_base import DONE, State, TaskStateMachine
from robot import wrap_rad

TEAM_DIR = Path(__file__).resolve().parent.parent
W, H = 640, 480


class Task3Door(TaskStateMachine):
    name = "task3"

    def build_states(self):
        return [
            State("arm_up", self.arm_up, next="out"),
            State("out", self.out, next="turn_lane"),
            State("turn_lane", self.turn_lane, next="lane"),
            State("lane", self.lane, next="turn_door"),
            State("turn_door", self.turn_door, next="to_door"),
            State("to_door", self.to_door, next="find_handle"),
            State("find_handle", self.find_handle, next="approach_handle"),
            State("approach_handle", self.approach_handle, next="aim"),
            State("aim", self.aim, next="press", checkpoint="at_door"),
            State("press", self.press, next="open_wide"),       # 壓門把 + 邊壓邊推（門開了才往下走）
            State("open_wide", self.open_wide, next=DONE),
        ]

    # ---------- 手臂 ----------
    def arm(self, ctx, pose):
        a1, a2, g = (float(v) for v in pose)
        ctx.log.info("手臂 → %g / %g / %g", a1, a2, g)
        return ctx.robot.set_arm(axis1=a1, axis2=a2, gripper=g)

    def arm_async(self, ctx, pose):
        """手臂指令放到背景（約 5 秒），跟開車重疊；用 wait_arm() 等它完成。"""
        self.wait_arm()
        self._arm_thread = threading.Thread(target=self.arm, args=(ctx, pose), daemon=True)
        self._arm_thread.start()

    def wait_arm(self):
        t = getattr(self, "_arm_thread", None)
        if t is not None:
            t.join()
            self._arm_thread = None

    # ---------- 開始：手臂抬起（不擋相機）----------
    def on_start(self, ctx):
        self.arm_async(ctx, self.params["arm_look"])

    def find_handle_px(self, ctx, save_name=None):
        """拍照 + 顏色找門把 → {"ball_u", "ball_v", "ball_px", "rod_u", "area"} 或 None；標記後的照片存到 log/detect。"""
        img = ctx.image()
        if img is None:
            return None
        p = self.params
        r = find_gold_handle(img, p["handle_hsv_lo"], p["handle_hsv_hi"], int(p["handle_min_px"]))
        if save_name:
            import cv2
            vis = img.copy()
            if r:
                cv2.circle(vis, (int(r["ball_u"]), int(r["ball_v"])), max(4, r["ball_px"] // 2 + 2), (255, 0, 255), 2)
                cv2.line(vis, (int(r["rod_u"]), 0), (int(r["rod_u"]), H - 1), (255, 0, 255), 1)
            path = ctx.robot.run_dir / "detect" / f"{save_name}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), vis)
        return r

    def ball_left_m(self, u, dist_m):
        """圓球的影像 u 座標 + laser 到門牆的距離 → 圓球在 laser 左方幾公尺（車子正對門牆時）。"""
        b = self.bearing_deg((u, 0, u, 0))
        return (dist_m - float(self.params["handle_protrude_m"])) * math.tan(math.radians(b))

    def bearing_deg(self, det):
        """框中心 → 方位（°，左正，相對 laser 前方）。沿用任務 1 擬合的相機模型（tasks.task1.bearing_*）。"""
        cam = self.cfg["tasks"]["task1"]
        u = (det[0] + det[2]) / 2
        raw = math.degrees(math.atan((W / 2 - u) / float(cam["camera_f_px"])))
        return float(cam["bearing_k"]) * raw + float(cam["bearing_b"])

    # ---------- 門牆（LiDAR）----------
    def door_wall(self, ctx, scan=None):
        """擬合正前方的門牆 → (laser 到牆的垂直距離 m, 車頭偏離「正對牆」的角度 rad，左正) 或 (None, None)。"""
        scan = scan or ctx.scan()
        dist, ang, lin, n = wall_distance(scan, 0.0, float(self.params["wall_fit_half_deg"]), 4.0)
        if dist is None or lin < 0.9:
            return None, None
        # 正對牆時牆線方向是 ±90°；車頭往左偏 δ，牆線看起來就轉 −δ
        delta = wrap_rad(math.pi / 2 - ang)
        if delta > math.pi / 2:
            delta -= math.pi
        return dist, delta

    def door_gap_lat(self, ctx):
        """LiDAR 找門板鉸鏈那側的門縫：牆後面 2～12 cm、左右幾乎同一個位置的一排點。
        回傳門縫在「沿門牆、laser 左方」幾公尺（門縫在右邊 → 負），找不到回傳 None。
        2026-12-06 log：離門牆 0.45 m 和壓門把的位置都看得到 2～3 點，跟真實左右位置一致到 0.5 cm（0.85 m 時常看不到）。"""
        p = self.params
        scan = ctx.scan()
        dist, ang, lin, _ = wall_distance(scan, 0.0, float(p["wall_fit_half_deg"]), 4.0)
        if dist is None or lin < 0.9:
            return None
        delta = wrap_rad(math.pi / 2 - ang)
        if delta > math.pi / 2:
            delta -= math.pi
        nx, ny = math.cos(-delta), math.sin(-delta)          # laser 座標：指向門牆的法向
        tx, ty = -ny, nx                                     # 沿門牆、往左
        lats = []
        for i in scan.valid_indices():
            a = math.radians(scan.angles_deg[i])
            px, py = scan.ranges[i] * math.cos(a), scan.ranges[i] * math.sin(a)
            depth = px * nx + py * ny - dist
            lat = px * tx + py * ty
            if 0.02 <= depth <= 0.12 and abs(lat - float(p["gap_ref_m"])) <= float(p["gap_search_m"]):
                lats.append(lat)
        if not lats:
            return None
        lats.sort()
        # 最多點擠在 1 cm 內的那一群 = 門縫
        best = max(([x for x in lats if abs(x - c) <= 0.01] for c in lats), key=len)
        if len(best) < 2:
            return None
        return best[len(best) // 2]

    def gap_align(self, ctx):
        """轉向前（正對門牆、離門牆 pre_turn_wall_m）：用 LiDAR 門縫把左右對到 gap_ref_m。
        差超過 gap_tol_m → 倒退 gap_fix_back_m，沿修正過的線（drive_line 邊走邊修左右）開回來，最多 gap_fix_tries 次。"""
        p = self.params
        ref = float(p["gap_ref_m"])
        for k in range(int(p["gap_fix_tries"]) + 1):
            lat = self.door_gap_lat(ctx)
            if lat is None:
                ctx.log.warning("  LiDAR 找不到門縫，左右照相機的結果")
                return None
            shift = lat - ref                                  # laser 要往左移多少（門縫在 laser 左方 lat）
            ctx.log.info("  門縫在 laser 左方 %+.3f m（目標 %+.3f）→ 左右差 %+.3f m", lat, ref, shift)
            if abs(shift) <= float(p["gap_tol_m"]) or k == int(p["gap_fix_tries"]):
                return lat
            pose = ctx.pose()
            h_left = ctx.home_heading + math.pi / 2
            x0, y0 = pose.x + shift * math.cos(h_left), pose.y + shift * math.sin(h_left)
            back = float(p["gap_fix_back_m"])
            motion.drive_distance(ctx, -back, 0.1, rear_stop_m=0.05)
            r = motion.drive_line(ctx, x0, y0, ctx.home_heading, 0.0, float(p["approach_speed"]),
                                  front_stop_m=float(p["door_front_stop_m"]))
            ctx.log.info("  倒退 %.2f m 再沿修正過的線開回來：%s", back, r.short())
            self.square_up(ctx, "左右修正後")
        return None

    def square_up(self, ctx, label):
        """用門牆修正朝向估計，偏太多就轉回正對牆。回傳到牆的距離（量不到回傳 None）。"""
        dist, delta = self.door_wall(ctx)
        if dist is None:
            ctx.log.warning("%s：量不到門牆，朝向不修正", label)
            return None
        door_heading = ctx.home_heading                     # 門牆正對的方向 = 出發朝向（起點也是正對 −x）
        ctx.heading = wrap_rad(door_heading + delta)        # 門牆是絕對參考：直接校正朝向估計
        ctx.log.info("%s：離門牆 %.3f m，車頭偏 %+.1f°", label, dist, math.degrees(delta))
        if abs(math.degrees(delta)) > float(self.params["square_tol_deg"]):
            r = motion.spin_about_laser(ctx, -math.degrees(delta), float(self.params["spin_rate_radps"]))
            ctx.log.info("  轉回正對門牆：%s", r.short())
            dist, delta = self.door_wall(ctx)
            if dist is not None:
                ctx.heading = wrap_rad(door_heading + delta)
        return dist

    # ---------- 各狀態 ----------
    def arm_up(self, ctx, attempt):
        return StepResult.success("手臂抬起中（背景），出發")

    def out(self, ctx, attempt):
        """沿起點朝向直走 out_m（odom 沿線控制，不會被橋 / 骰子帶歪）。"""
        p = self.params
        return motion.drive_line(ctx, ctx.home.x, ctx.home.y, ctx.home_heading, float(p["out_m"]),
                                 float(p["cruise_speed"]))

    def turn_lane(self, ctx, attempt):
        want = ctx.home_heading + math.pi / 2
        angle = math.degrees(wrap_rad(want - ctx.heading))
        return motion.spin_about_laser(ctx, angle, float(self.params["spin_rate_radps"]))

    def lane(self, ctx, attempt):
        """往左（起點座標 +y）開到 lane_left_m：門前那條線。"""
        p = self.params
        x0, y0 = ctx.start_frame_to_map(float(p["out_m"]), 0.0)
        return motion.drive_line(ctx, x0, y0, ctx.home_heading + math.pi / 2, float(p["lane_left_m"]),
                                 float(p["cruise_speed"]))

    def turn_door(self, ctx, attempt):
        angle = math.degrees(wrap_rad(ctx.home_heading - ctx.heading))
        return motion.spin_about_laser(ctx, angle, float(self.params["spin_rate_radps"]))

    def to_door(self, ctx, attempt):
        """沿線開到離門牆 look_wall_m（LiDAR 量距離；先用門牆校正朝向）。"""
        p = self.params
        dist = self.square_up(ctx, "出發往門")
        if dist is None:
            return StepResult.failure(Fail.NOT_FOUND, "前方量不到門牆")
        go = dist - float(p["look_wall_m"])
        pose = ctx.pose()
        if go > 0.02:
            r = motion.drive_line(ctx, pose.x, pose.y, ctx.home_heading, go, float(p["cruise_speed"]))
            if not r.ok:
                return r
        dist = self.square_up(ctx, "到門前")
        return StepResult.success(f"到門前，離門牆 {dist if dist is not None else float('nan'):.2f} m")

    def find_handle(self, ctx, attempt):
        """顏色找門把圓球 → 圓球在 laser 左方幾公尺（handle_shots 張取中位數）→ 記下「laser 該走的線」。"""
        p = self.params
        self.wait_arm()
        dist, _ = self.door_wall(ctx)
        if dist is None:
            return StepResult.failure(Fail.NOT_FOUND, "量不到門牆")
        lefts = []
        for k in range(int(p["handle_shots"])):
            r = self.find_handle_px(ctx, f"handle_{attempt}_{k}")
            if r:
                lefts.append(self.ball_left_m(r["ball_u"], dist))
                ctx.log.info("  門把：圓球 u=%.0f v=%.0f（%d px）、直桿 u=%.0f → 圓球在 laser 左方 %+.3f m",
                             r["ball_u"], r["ball_v"], r["ball_px"], r["rod_u"], lefts[-1])
            ctx.sleep(0.2)
        if not lefts:
            return StepResult.failure(Fail.NOT_FOUND, "看不到門把（金色）")
        lefts.sort()
        left = lefts[len(lefts) // 2]
        # laser 要走的線：讓圓球落在 laser 左方 handle_ref_left_m（手動成功時的位置）
        shift = left - float(p["handle_ref_left_m"])           # laser 要往左移多少
        pose = ctx.pose()
        h = ctx.home_heading + math.pi / 2                     # 「左方」的地圖方向
        ctx.memory["handle_line"] = (pose.x + shift * math.cos(h), pose.y + shift * math.sin(h))
        ctx.log.info("★ 門把圓球在 laser 左方 %+.3f m（%d 張中位數）；要跟手動成功時一樣（%+.3f）→ laser 往左移 %+.3f m",
                     left, len(lefts), float(p["handle_ref_left_m"]), shift)
        return StepResult.success(f"找到門把：圓球在左方 {left:+.3f} m", handle_left_m=left)

    def approach_handle(self, ctx, attempt):
        """沿修正過左右的線（正對門牆）開到離門牆 pre_turn_wall_m（drive_line 邊走邊修左右）。"""
        p = self.params
        x0, y0 = ctx.memory["handle_line"]
        dist, _ = self.door_wall(ctx)
        if dist is None:
            return StepResult.failure(Fail.NOT_FOUND, "量不到門牆")
        go = dist - float(p["pre_turn_wall_m"])
        pose = ctx.pose()
        along0, lat0 = motion.line_errors(pose, x0, y0, ctx.home_heading)
        ctx.log.info("接近門把：離門牆 %.3f m → 往前 %.3f m，左右要修 %+.3f m", dist, go, -lat0)
        if go > 0.01:
            r = motion.drive_line(ctx, x0, y0, ctx.home_heading, along0 + go, float(p["approach_speed"]),
                                  front_stop_m=float(p["door_front_stop_m"]))
            if not r.ok:
                return r
        dist = self.square_up(ctx, "轉向前")
        self.gap_align(ctx)                                    # LiDAR 門縫：左右對準到 0.6 cm 內
        r = self.find_handle_px(ctx, f"handle_final_{attempt}")    # 再看一次（記 log，給調參數用）
        if r and dist is not None:
            ctx.log.info("  最後確認：圓球在 laser 左方 %+.3f m（目標 %+.3f）", self.ball_left_m(r["ball_u"], dist),
                         float(p["handle_ref_left_m"]))
        return StepResult.success(f"停在門把前，離門牆 {dist if dist is not None else float('nan'):.3f} m")

    def aim(self, ctx, attempt):
        """轉到壓門把的位置，夾爪從門把「上方」過去：
        1. 量門牆；還沒轉就往右轉 press_turn_deg（turn_by：跟手動一樣繞右側轉軸），已經轉過（重試）只補差的角度
        2. 角度修到 press_angle_deg，退到「目標垂直距離 + press_raise_back_m」
        3. 舉起手臂到 press_arm[0]（夾爪在門把高度之上）；舉的途中被擋住（夾爪在門把下面）→ 再退一點重舉
        4. 往前開到目標垂直距離 press_perp_m（夾爪在門把上方往前移）
        （2026-12-06 Unity 第 1 次：直接在 0.31 m 舉手臂，夾爪從下面撞到門把、卡在 67°，之後壓空）"""
        p = self.params
        want = math.radians(float(p["press_angle_deg"]))
        perp = float(p["press_perp_m"]) + float(ctx.memory.get("press_offset_m", 0.0))
        back = float(p["press_raise_back_m"])
        dist, delta = self.door_wall(ctx)
        if dist is None:
            return StepResult.failure(Fail.NOT_FOUND, "量不到門牆")
        turn = math.degrees(wrap_rad(want - delta))
        if abs(turn) > 8:                                     # 還沒轉（或差很多）→ 繞轉軸轉
            r = motion.turn_by(ctx, turn, check_clearance=False)
            ctx.log.info("轉向門把（補 %+.1f°）：%s", turn, r.short())
        # 角度 + 「退開的距離」
        if not self.wall_pose(ctx, want, perp + back):
            return StepResult.failure(Fail.NOT_FOUND, "轉向後量不到門牆")
        for k in range(3):
            res = self.arm(ctx, p["press_arm"][0])
            after = getattr(res, "after", None)
            if not after or float(after[0]) - float(p["press_arm"][0][0]) <= float(p["press_stall_deg"]):
                break
            ctx.log.warning("  舉手臂被擋住（停在 %.1f°，夾爪在門把下面）→ 手臂收回、再退 4 cm", float(after[0]))
            self.arm(ctx, p["arm_look"])
            back += 0.04
            self.wall_pose(ctx, want, perp + back)
        # 夾爪在門把上方，往前到壓門把的距離
        if not self.wall_pose(ctx, want, perp):
            return StepResult.failure(Fail.NOT_FOUND, "量不到門牆")
        dist, delta = self.door_wall(ctx)
        lat = self.door_gap_lat(ctx)
        ctx.log.info("  壓門把位置：門縫在 laser 左方 %s（第 6、7 次壓得好的時候約 −0.460）",
                     f"{lat:+.3f} m" if lat is not None else "量不到")
        return StepResult.success(f"對準門把：離門牆 {dist:.3f} m、偏 {math.degrees(delta):+.1f}°")

    def wall_pose(self, ctx, want_rad, perp_m):
        """用門牆（LiDAR）修到「車頭偏離正對門 want_rad、laser 離門牆垂直 perp_m」。量不到門牆回傳 False。"""
        p = self.params
        for _ in range(4):
            dist, delta = self.door_wall(ctx)
            if dist is None:
                return False
            ctx.heading = wrap_rad(ctx.home_heading + delta)
            err_a = math.degrees(wrap_rad(want_rad - delta))
            err_d = dist - perp_m
            ctx.log.info("  門牆：垂直 %.3f m（目標 %.3f）、車頭偏 %+.1f°（目標 %+.1f°）", dist, perp_m,
                         math.degrees(delta), math.degrees(want_rad))
            if abs(err_a) > float(p["square_tol_deg"]):
                motion.spin_about_laser(ctx, err_a, float(p["spin_rate_radps"]))
                continue
            if abs(err_d) <= 0.01:
                return True
            # 沿車頭方向前後移，垂直距離變化 = 移動量 × cos(偏角)
            motion.drive_distance(ctx, err_d / max(math.cos(delta), 0.5), 0.05, front_stop_m=-0.5,
                                  low_obstacle=True, rear_stop_m=0.05)
        return True

    def press(self, ctx, attempt):
        """夾爪合起來，從門把上方一步步往下壓（press_arm），「邊壓邊推」：
        - 手臂到不了目標超過 press_stall_deg = 被門把擋住 = 壓到了；從 press_probe_from 開始，
          每壓到一次就往前推 press_probe_m，LiDAR 量門的角度 ≥ door_open_min_deg = 門開了
        - 壓到之後手臂突然到得了目標 = 夾爪從門把上滑掉 → 不再往下壓（壓空再推沒用）
        - 都沒開 → 手臂收回、退回推過的距離，換 press_variants 的下一個距離（回 aim 重新對準）
        （2026-12-06 Unity：先壓到底再推 → 門鎖沒開；手動成功是壓著門把時推 f 0.03 兩次就開了。
          第 3 次自動：壓到 79° 時門把壓得最深，再壓 105 夾爪就滑掉了）"""
        p = self.params
        stall = float(p["press_stall_deg"])
        pressed = slipped = False
        pushed = 0.0
        last_stop = None                                       # 上一次被門把擋住時手臂停在哪
        for pose in p["press_arm"][1:]:                        # press_arm[0]（舉起、夾爪合起來）aim 已經做了
            res = self.arm(ctx, pose)
            after = getattr(res, "after", None)
            if not after:
                continue
            target, actual = float(pose[0]), float(after[0])
            if target - actual > stall:
                pressed = True
                last_stop = actual
                ctx.log.info("  手臂到不了 %.0f°（停在 %.1f°）→ 壓著門把", target, actual)
            elif pressed and target - actual <= 1.5 and actual - last_stop > float(p["press_slip_deg"]):
                # 滑掉 = 手臂一下子到達目標、比上次被擋住的位置多走很多（第 3 次：79 → 106）。
                # 邊壓邊推時門把會跟著往下，手臂會慢慢接近目標（第 6 次：78.5 → 89 → 90.7），那不是滑掉
                slipped = True
                ctx.log.warning("  手臂一下子到了 %.0f°（%.1f°，上次停在 %.1f°）→ 夾爪從門把上滑掉了，不再往下壓",
                                target, actual, last_stop)
                break
            elif pressed:
                last_stop = actual
                ctx.log.info("  手臂到了 %.1f°（目標 %.0f°）→ 門把跟著往下，繼續壓著推", actual, target)
            elif target >= float(p["press_expect_max"]):
                # 門把高度在 axis1 約 68～74°：手臂順利到了 press_expect_max 都沒被擋住 = 沒壓到，不用再往下浪費時間
                ctx.log.warning("  手臂順利到了 %.1f°（門把應該在 68～74°）都沒被擋住 → 沒壓到門把，提早結束", actual)
                break
            if pressed and target >= float(p["press_probe_from"]) and pushed < float(p["push_m"]):
                # 照手動成功的做法：手臂目標 85 壓著（停在約 74），每次往前推一小段（手動 f 0.03 實際走 2 cm），
                # 推一次量一次門的角度；連續推不動 2 次就換下一個更深的壓法
                if "door_line" not in ctx.memory:
                    self.remember_wall(ctx)                    # 推之前（門還關著）記下門牆
                stuck = 0
                while pushed < float(p["push_m"]) and stuck < 2:
                    r = self.push(ctx, float(p["press_probe_m"]), float(p["push_speed"]), 0.0, "壓著推")
                    moved = float(r.data.get("travelled_m", 0.0))
                    pushed += moved
                    stuck = stuck + 1 if moved < 0.005 else 0
                    ang, n = self.door_angle(ctx)
                    ctx.log.info("  已推 %.2f m，門的角度：%s（%d 點）", pushed,
                                 f"{ang:.0f}°" if ang is not None else "量不到", n)
                    if ang is not None and ang >= float(p["door_open_min_deg"]):
                        ctx.checkpoint("door_open")
                        ang = self.keep_pushing(ctx, ang, pushed)
                        return StepResult.success(f"門開了：{ang:.0f}°（壓著門把慢慢推）", door_deg=ang)
        self.find_handle_px(ctx, f"pressed_{attempt}")
        why = "夾爪滑掉" if slipped else ("壓到了但門沒開" if pressed else "沒壓到門把")
        variants = p["press_variants"]
        k = int(ctx.memory.get("press_variant", 0)) + 1
        if k >= len(variants):
            return StepResult.failure(Fail.ERROR, f"試了 {len(variants)} 次門都沒開（最後一次：{why}）", give_up="abort")
        ctx.memory["press_variant"] = k
        ctx.memory["press_offset_m"] = float(variants[k])
        ctx.memory.pop("door_line", None)
        ctx.log.warning("  %s → 手臂收回、退 %.2f m，換離門牆 %+.2f m 再試", why, pushed, float(variants[k]))
        self.arm(ctx, p["arm_look"])
        if pushed > 0.005:
            motion.drive_distance(ctx, -pushed, 0.05, rear_stop_m=0.05)
        return StepResult.success(f"{why}，重新對準", next_state="aim")

    def keep_pushing(self, ctx, ang, pushed):
        """門鎖開了之後不放開、不後退：手臂繼續壓著，慢慢往前推（slow_push_step_m / slow_push_speed），
        每推一段量一次門的角度，到 open_target_deg 或推不動（連續 2 次）或推了 slow_push_max_m 就停。
        （2026-12-07 組內決定：不要後退再衝，實體車怕撞壞。推不到目標時 open_wide 才退回去慢慢衝）"""
        p = self.params
        target = float(p["open_target_deg"])
        extra, stuck = 0.0, 0
        while ang is not None and ang < target and extra < float(p["slow_push_max_m"]) and stuck < 2:
            r = self.push(ctx, float(p["slow_push_step_m"]), float(p["slow_push_speed"]), 0.0, "慢慢推門")
            moved = float(r.data.get("travelled_m", 0.0))
            extra += moved
            stuck = stuck + 1 if moved < 0.005 else 0
            a2, n = self.door_angle(ctx)
            ctx.log.info("  再推 %.2f m（共 %.2f m），門的角度：%s（%d 點）", extra, pushed + extra,
                         f"{a2:.0f}°" if a2 is not None else "量不到", n)
            if a2 is not None:
                ang = a2
        ctx.memory["door_deg"] = ang
        ctx.log.info("  慢慢推完：門 %s（目標 %.0f°）", f"{ang:.0f}°" if ang is not None else "量不到", target)
        return ang if ang is not None else float("nan")

    def remember_wall(self, ctx):
        """推門前（門還關著）：把門牆記成地圖上的直線 → ctx.memory["door_line"] = (垂足 x, 垂足 y, 法向角)。
        法向 = 從車子指向牆。之後推門只往前走、不轉向，短距離 odom 位置很準，可以用這條線量門轉了幾度。"""
        dist, delta = self.door_wall(ctx)
        pose = ctx.pose()
        if dist is None or pose is None:
            return None
        nd = pose.yaw - delta                               # 車頭 = 法向 + delta → 法向 = 車頭 − delta
        foot = (pose.x + dist * math.cos(nd), pose.y + dist * math.sin(nd))
        ctx.memory["door_line"] = (foot[0], foot[1], nd)
        lat = self.door_gap_lat(ctx)                         # 門縫（鉸鏈那側）在垂足左方 lat
        if lat is not None:
            ctx.memory["door_gap_map"] = (foot[0] - lat * math.sin(nd), foot[1] + lat * math.cos(nd))
        return foot

    def door_angle(self, ctx):
        """LiDAR 量門轉了幾度：門牆後面（推開的方向）的點 = 門板 → 擬合直線 → 跟門牆的夾角。
        回傳 (角度°, 點數)；量不到回傳 (None, 點數)。"""
        line = ctx.memory.get("door_line")
        scan, pose = ctx.scan(), ctx.pose()
        if line is None or pose is None:
            return None, 0
        pts = []
        for i in scan.valid_indices():
            a = pose.yaw + math.radians(scan.angles_deg[i])
            pts.append((pose.x + scan.ranges[i] * math.cos(a), pose.y + scan.ranges[i] * math.sin(a)))
        p = self.params
        return door_angle_from_points(pts, line, float(p["door_behind_min_m"]), float(p["door_width_m"]),
                                      float(p["door_lateral_m"]))

    def push(self, ctx, distance_m, speed, w, label):
        """慢慢往前推 distance_m（不用防撞：本來就要碰門）。推不動（odom 位置 stuck_sec 秒都沒變）就停。
        回傳的 travelled_m = 實際往前走了多少。"""
        p = self.params
        scan = ctx.scan()
        xy0 = ctx.odom_xy(scan)
        last_xy, last_t = xy0, time.monotonic()
        travelled = 0.0
        stuck = False
        try:
            while travelled < distance_m:
                ctx.check()
                ctx.robot.drive(speed, w)
                time.sleep(ctx.dt)
                xy = ctx.odom_xy(ctx.scan())
                travelled = math.hypot(xy[0] - xy0[0], xy[1] - xy0[1])
                if math.hypot(xy[0] - last_xy[0], xy[1] - last_xy[1]) > 0.005:
                    last_xy, last_t = xy, time.monotonic()
                elif time.monotonic() - last_t > float(p["stuck_sec"]):
                    stuck = True
                    break
        finally:
            ctx.robot.stop()
        ctx.log.info("  %s：往前 %.3f m%s", label, travelled, "（推不動，停下）" if stuck else "")
        return StepResult.success(f"{label}：往前 {travelled:.2f} m", travelled_m=travelled, stuck=stuck)

    def side_wall_delta(self, ctx, nd):
        """門開了以後量車頭偏離正對門牆幾度（左正）：整圈 LiDAR 找「最長的一條直線」= 門牆
        （門兩邊的牆在同一條線上，比 0.8 m 的門板長），只接受法向離預期 ±side_wall_tol_deg 內的。
        2026-12-06 Unity（logs/20261206_230457_task3）：原本只看左邊 25～45° 扇形，車子轉了 −41° 之後
        扇形打到轉開的門板，量出 −30 / −64 / −36° 亂跳，車頭轉到跟牆平行 → open_wide 超時。量不到回傳 None。"""
        p = self.params
        expect = wrap_rad(nd - ctx.heading)                  # 預期：從 laser 指向門牆的法向（laser 座標）
        r = wall_line_ransac(ctx.scan(), expect, float(p["side_wall_tol_deg"]), float(p["side_wall_range_m"]),
                             min_inliers=int(p["side_wall_min_pts"]))
        if r is None:
            return None
        _dist, normal, n = r
        return -normal                                       # 車頭往左偏 δ，牆的法向看起來在 −δ

    def square_side(self, ctx, nd):
        """用門旁邊的牆把車頭轉回正對門（法向 nd）。門板轉開了不能用正前方的牆量。"""
        p = self.params
        for _ in range(3):
            delta = self.side_wall_delta(ctx, nd)
            if delta is None:
                ctx.log.warning("  門旁邊的牆量不到，朝向照 odom")
                turn = math.degrees(wrap_rad(nd - ctx.heading))
            else:
                ctx.heading = wrap_rad(nd + delta)
                turn = -math.degrees(delta)
            ctx.log.info("  車頭偏離正對門 %+.1f°（%s）", -turn, "門旁邊的牆" if delta is not None else "odom")
            if abs(turn) <= float(p["square_tol_deg"]):
                return
            motion.spin_about_laser(ctx, turn, float(p["spin_rate_radps"]))

    def ram_line(self, ctx, nd):
        """LiDAR 找門洞（門牆直線上的點沿牆排開，最大的空隙 = 門開了的洞），回傳推門線上的一點（地圖座標，在門牆上）
        或 (None, None)。laser 要在門洞中心右邊 ram_laser_offset_m（車身左 0.20 / 右 0.17 → 車身中心在 laser 左 0.015）。
        2026-12-07 Unity（logs/20261207_223606_task3）：照門縫 + 0.38 m 算的線，laser 其實在門洞中心左邊 0.27 m，
        車身撞左邊門框、在門口被扭 40°。門洞（門框內）約 0.63 m 寬，車寬 0.37，兩邊各只剩約 0.13 m。"""
        p = self.params
        pose = ctx.pose()
        scan = ctx.scan()
        r = wall_line_ransac(scan, wrap_rad(nd - ctx.heading), float(p["side_wall_tol_deg"]), float(p["side_wall_range_m"]),
                             min_inliers=int(p["side_wall_min_pts"]))
        if r is None or pose is None:
            return None, None
        dist, normal, _n = r
        found = doorway_from_scan(scan, dist, normal, float(p["doorway_min_m"]), float(p["doorway_max_m"]))
        if found is None:
            ctx.log.warning("  LiDAR 找不到門洞（門牆上 %.2f～%.2f m 寬的空隙）", float(p["doorway_min_m"]), float(p["doorway_max_m"]))
            return None, None
        lo, hi = found
        want = (lo + hi) / 2 - float(p["ram_laser_offset_m"])     # laser 要在 laser 左方 want 的地方
        ctx.log.info("  門洞：laser 左方 %+.3f ～ %+.3f m（寬 %.2f m，中心 %+.3f）→ laser 要往左移 %+.3f m",
                     lo, hi, hi - lo, (lo + hi) / 2, want)
        # 「沿門牆往左」= 法向（laser 座標）轉 +90° 再換到地圖
        h = ctx.heading
        lx, ly = -math.sin(h + normal), math.cos(h + normal)
        px, py = pose.x + want * lx, pose.y + want * ly
        # 推到門牆上（沿 nd 方向）
        return px + dist * math.cos(nd), py + dist * math.sin(nd)

    def open_wide(self, ctx, attempt):
        """門鎖開了（門往外轉了幾度）之後，用「車身」衝過門檻把門推開：
        1. 手臂收起來、倒退 wide_back_m；用門牆（整圈 LiDAR 最長直線）量朝向
        2. 轉向「推門線上、離門牆 ram_stage_m」的點、開過去、轉正（推門線 = 門縫往把手那側 wide_gap_m ≈ 門中間）
        3. 沿推門線往前衝，laser 過門牆 ram_past_m 停（門口地上有石頭門檻，慢速前輪可能頂住：2026-12-06 第 12 次）。
           速度照 ram_speeds 由慢到快試，過了門牆放慢到 ram_after_speed；卡在門牆前才退回起跑點、換快一點再衝
        4. LiDAR 量門的角度：PDF 沒規定角度；CastleScore 參考值 > 20° / > 65°，目標 open_target_deg
        （手臂往前伸推門的做法 2026-12-07 Unity 失敗：停在門檻前時夾爪已經頂到牆，手臂動不了，門只到 3～5°）"""
        p = self.params
        target = float(p["open_target_deg"])
        line = ctx.memory.get("door_line")
        if line is None:
            return StepResult.success("沒有記下門牆，跳過推開門")
        fx, fy, nd = line
        done = ctx.memory.get("door_deg")
        if done is not None and done == done and done >= target:  # 壓著門把慢慢推就夠了（done == done：不是 nan）
            self.find_handle_px(ctx, "door_end")
            return StepResult.success(f"門已經開到 {done:.0f}°（壓著門把慢慢推），不用再衝", door_deg=done)
        ctx.log.warning("  慢慢推只到 %s → 退回去慢慢衝", f"{done:.0f}°" if done is not None else "量不到")
        tx, ty = -math.sin(nd), math.cos(nd)                   # 沿門牆往左（面向門時）
        nx, ny = math.cos(nd), math.sin(nd)
        self.arm(ctx, p["arm_look"])
        motion.drive_distance(ctx, -float(p["wide_back_m"]), 0.08, rear_stop_m=0.05)
        self.square_side(ctx, nd)                              # 先用門牆校正朝向估計
        x0, y0 = self.ram_line(ctx, nd)
        if x0 is None:
            return StepResult.failure(Fail.NOT_FOUND, "LiDAR 找不到門洞，不衝（避免撞門框）", give_up="abort")
        stage = float(p["ram_stage_m"])
        # 由慢到快試（實體車怕撞壞）：卡在門牆前（沒衝過門檻）才退回起跑點、換快一點的速度
        speeds = [float(v) for v in p["ram_speeds"]]
        after = float(p["ram_after_speed"])

        def ram_speed_at(along, fast=None):
            return fast if along < 0.0 else min(fast, after)    # 過了門牆就放慢，免得衝太深
        ang = None
        for k, speed in enumerate(speeds):
            # 起跑點：推門線上、離門牆 stage（繞 laser 轉向 → 直直開過去 → 轉正 → 沿線修左右）
            gx, gy = x0 - stage * nx, y0 - stage * ny
            pose = ctx.pose()
            dist = math.hypot(gx - pose.x, gy - pose.y)
            _al, lat0 = motion.line_errors(pose, x0, y0, nd)
            if dist > 0.03:
                turn = math.degrees(wrap_rad(math.atan2(gy - pose.y, gx - pose.x) - ctx.heading))
                if abs(lat0) <= 0.04 and abs(turn) > 100:      # 已經在推門線上、起跑點在正後方：直接倒退
                    motion.drive_distance(ctx, -dist, 0.08, rear_stop_m=0.05)
                else:
                    # 左右差很多：一定要轉過去開（2026-12-07 第 2 次：只倒退沒有橫移，起跑時還偏 0.26 m、撞門框）
                    ctx.log.info("推開門：先到起跑點（推門線上離門牆 %.2f m，%.2f m 外，轉 %+.0f°）", stage, dist, turn)
                    motion.spin_about_laser(ctx, turn, float(p["spin_rate_radps"]))
                    motion.drive_distance(ctx, dist, float(p["approach_speed"]), front_stop_m=0.0, low_obstacle=True)
            self.square_side(ctx, nd)
            nx0, ny0 = self.ram_line(ctx, nd)                  # 到起跑點後再量一次門洞（比較近、比較準）
            if nx0 is not None:
                x0, y0 = nx0, ny0
            pose = ctx.pose()
            along, lat = motion.line_errors(pose, x0, y0, nd)
            ctx.log.info("  第 %d 次衝門：離門牆 %.2f m、左右偏 %+.3f m，用 %.2f m/s 衝到門牆後 %.2f m",
                         k + 1, -along, lat, speed, float(p["ram_past_m"]))
            r = motion.drive_line(ctx, x0, y0, nd, float(p["ram_past_m"]), speed, front_stop_m=-1.0,
                                  low_obstacle=True, speed_at=lambda a, v=speed: ram_speed_at(a, v))
            pose = ctx.pose()
            along, lat = motion.line_errors(pose, x0, y0, nd)
            ctx.log.info("  %s → laser 在門牆後 %+.2f m（左右偏 %+.3f m）", r.short(), along, lat)
            ang, n = self.door_angle(ctx)
            ctx.log.info("  門的角度：%s（%d 點）", f"{ang:.0f}°" if ang is not None else "量不到", n)
            if along > 0.0 or (ang is not None and ang >= target):
                break                                          # 過了門牆（門被車身推開）
            if k + 1 < len(speeds):
                ctx.log.warning("  沒衝過門檻（laser 還在門牆前 %.2f m）→ 退回起跑點，用 %.2f m/s 再衝", -along, speeds[k + 1])
        self.find_handle_px(ctx, "door_end")                   # 結束時拍一張（存 detect/door_end*.jpg，看門有沒有開）
        if ang is not None and ang >= target:
            return StepResult.success(f"門開到 {ang:.0f}°（目標 {target:.0f}°）", door_deg=ang)
        ctx.log.warning("⚠ 門的角度 %s，沒確認超過 %.0f° → 請看畫面（車身在門口時 LiDAR 常量不到門板）",
                        f"{ang:.0f}°" if ang is not None else "量不到", target)
        return StepResult.success(f"推開門：門 {ang if ang is not None else float('nan'):.0f}°（未確認）", door_deg=ang)


def doorway_from_scan(scan, wall_dist, normal, min_w=0.45, max_w=0.95, inlier_m=0.02, max_lat=1.2):
    """門牆直線上的 LiDAR 點沿牆（laser 左方 = 正）排開，找寬度在 [min_w, max_w] 之間、離正前方最近的空隙 = 門洞。
    回傳 (右緣, 左緣)（laser 左方幾公尺）或 None。"""
    nx, ny = math.cos(normal), math.sin(normal)
    tx, ty = -ny, nx
    lat = []
    for i in scan.valid_indices():
        a = math.radians(scan.angles_deg[i])
        px, py = scan.ranges[i] * math.cos(a), scan.ranges[i] * math.sin(a)
        if abs(px * nx + py * ny - wall_dist) <= inlier_m:
            v = px * tx + py * ty
            if abs(v) <= max_lat:
                lat.append(v)
    lat.sort()
    best = None
    for a, b in zip(lat, lat[1:]):
        w = b - a
        if min_w <= w <= max_w:
            c = abs((a + b) / 2)
            if best is None or c < best[0]:
                best = (c, a, b)
    return None if best is None else (best[1], best[2])


def wall_line_ransac(scan, expect_normal_rad, tol_deg=50.0, max_range_m=2.5, inlier_m=0.015, min_inliers=15):
    """整圈 LiDAR 找點數最多的直線（RANSAC，固定取點組合、結果不隨機）。
    只考慮「從 laser 指向直線的法向」離 expect_normal_rad ±tol_deg 內的直線。
    回傳 (laser 到直線的距離 m, 法向角 rad（laser 座標，左正）, 點數) 或 None。"""
    import numpy as np
    pts = []
    for i in scan.valid_indices():
        if scan.ranges[i] <= max_range_m:
            a = math.radians(scan.angles_deg[i])
            pts.append((scan.ranges[i] * math.cos(a), scan.ranges[i] * math.sin(a)))
    if len(pts) < min_inliers:
        return None
    P = np.asarray(pts)
    n = len(P)
    best = None
    tol = math.radians(tol_deg)
    for gap in (2, 4, 7, 11, 16):                            # 相鄰幾條射線的點兩兩配對成候選直線
        A, B = P[:-gap], P[gap:]
        d = B - A
        L = np.hypot(d[:, 0], d[:, 1])
        ok = L > 0.03
        nx, ny = -d[ok, 1] / L[ok], d[ok, 0] / L[ok]         # 單位法向
        c = nx * A[ok, 0] + ny * A[ok, 1]                     # 直線：nx·x + ny·y = c
        flip = c < 0
        nx[flip], ny[flip], c[flip] = -nx[flip], -ny[flip], -c[flip]   # 法向一律從 laser 指向直線
        ang = np.arctan2(ny, nx)
        good = np.abs((ang - expect_normal_rad + np.pi) % (2 * np.pi) - np.pi) <= tol
        if not good.any():
            continue
        nx, ny, c = nx[good], ny[good], c[good]
        res = np.abs(P[:, 0][None, :] * nx[:, None] + P[:, 1][None, :] * ny[:, None] - c[:, None])
        cnt = (res <= inlier_m).sum(axis=1)
        k = int(np.argmax(cnt))
        if best is None or cnt[k] > best[0]:
            best = (int(cnt[k]), res[k] <= inlier_m)
    if best is None or best[0] < min_inliers:
        return None
    Q = P[best[1]]                                           # 用內點重新擬合（最小平方）
    m = Q.mean(axis=0)
    w, v = np.linalg.eigh((Q - m).T @ (Q - m))
    nx, ny = v[:, 0]
    c = nx * m[0] + ny * m[1]
    if c < 0:
        nx, ny, c = -nx, -ny, -c
    return float(c), math.atan2(ny, nx), int(best[0])


def door_angle_from_points(pts, line, behind_min_m=0.04, width_m=0.8, lateral_m=0.8, inlier_m=0.012):
    """門轉了幾度（0 = 關著，90 = 跟牆垂直）。
    pts：LiDAR 點（地圖座標）；line = (門牆垂足 x, y, 法向角：從車子指向牆)。
    只取「門牆後面 behind_min_m ～ width_m、左右 lateral_m 以內」的點（推開的門板轉到牆後面），
    用 RANSAC 找「最多點落在上面」的直線（門框邊緣那一排垂直的點不會把結果拉歪），
    直線跟門牆方向的夾角就是門的角度。點不夠（< 4）回傳 (None, 點數)。
    （2026-12-06 第 7 次 Unity：門板真的轉了約 10.6°，舊版主成分擬合被門框邊緣的點拉成 3～4°）"""
    fx, fy, nd = line
    n = (math.cos(nd), math.sin(nd))
    t = (-n[1], n[0])
    sel = []
    for x, y in pts:
        dx, dy = x - fx, y - fy
        depth = dx * n[0] + dy * n[1]
        lat = dx * t[0] + dy * t[1]
        if behind_min_m <= depth <= width_m and abs(lat) <= lateral_m:
            sel.append((lat, depth))
    if len(sel) < 4:
        return None, len(sel)
    best = None
    for i in range(len(sel)):
        for j in range(i + 1, len(sel)):
            (x1, y1), (x2, y2) = sel[i], sel[j]
            L = math.hypot(x2 - x1, y2 - y1)
            if L < 0.05:                                       # 兩點太近，方向不準
                continue
            ux, uy = (x2 - x1) / L, (y2 - y1) / L
            inl = [k for k, (x, y) in enumerate(sel) if abs((x - x1) * uy - (y - y1) * ux) <= inlier_m]
            if best is None or len(inl) > len(best):
                best = inl
    if best is None or len(best) < 4:
        return None, len(sel)
    # 用內點做主成分，求精確方向
    mx = sum(sel[k][0] for k in best) / len(best)
    my = sum(sel[k][1] for k in best) / len(best)
    sxx = sum((sel[k][0] - mx) ** 2 for k in best)
    syy = sum((sel[k][1] - my) ** 2 for k in best)
    sxy = sum((sel[k][0] - mx) * (sel[k][1] - my) for k in best)
    theta = 0.5 * math.atan2(2 * sxy, sxx - syy)               # 主方向（「牆方向, 深度」座標）
    ang = math.degrees(math.atan2(abs(math.sin(theta)), abs(math.cos(theta))))
    return ang, len(best)


def find_gold_handle(img, lo, hi, min_px=150):
    """用顏色找門把（金色直桿 + 橫桿 + 圓球）：HSV 範圍 lo～hi 的最大一塊。
    圓球 = 這一塊最右邊的點往左半個圓球；直桿 = 像素最多的那一行。
    回傳 {"ball_u", "ball_v", "ball_px"（圓球高度）, "rod_u", "area"} 或 None。
    2026-12-05 三次 log（門前 0.85 m）：圓球 u 357～362、20～21 px，草地 / 竹牆 / 石牆 / 門板都不會被誤認。"""
    import cv2
    import numpy as np
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, tuple(int(v) for v in lo), tuple(int(v) for v in hi))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))   # 去掉零星雜點
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[k, cv2.CC_STAT_AREA] < min_px:
        return None
    ys, xs = np.nonzero(lab == k)
    u_r = int(xs.max())
    v_ball = float(np.median(ys[xs >= u_r - 2]))
    near = (xs > u_r - 25) & (np.abs(ys - v_ball) < 15)               # 圓球附近的像素
    h = int(ys[near].max() - ys[near].min() + 1)
    return {"ball_u": float(u_r - h / 2), "ball_v": v_ball, "ball_px": h,
            "rod_u": float(np.bincount(xs).argmax()), "area": int(stats[k, cv2.CC_STAT_AREA])}
