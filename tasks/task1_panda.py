"""任務 1：辨識熊貓 → 夾起 → 運回藍色起點區（目標：藍熊貓，離起點最近）。

流程：
    arm_up → face_panda → detect（YOLO 辨識熊貓）→ approach → grasp（計分點 grasped）→ lift → return_home（計分點 home）→ DONE

夾取姿勢（2026-12-04 Unity 用 arm_console 試出來，logs/20261204_235151_arm_console）：
    laser 離熊貓約 0.42 m → 張開 95/150/100 → 夾 95/150/0 → 舉起 80 → 60 → 40（gripper 保持 0）
    （axis1 變小 = 夾爪往上抬；95 時張開的爪子剛好在熊貓頭 / 脖子兩側）

參數在 config/tasks.yaml 的 tasks.task1（座標用「起點座標系」：x = 出發時車頭方向、y = 左方）。
"""

from __future__ import annotations

import math
from pathlib import Path

from core import motion
from core.result import Fail, StepResult
from core.task_base import DONE, State, TaskStateMachine

TEAM_DIR = Path(__file__).resolve().parent.parent


class Task1Panda(TaskStateMachine):
    name = "task1"

    def build_states(self):
        return [
            State("arm_up", self.arm_up, next="face_panda"),
            State("face_panda", self.face_panda, next="detect"),
            State("detect", self.detect, next="approach"),
            State("approach", self.approach, next="grasp"),
            State("grasp", self.grasp, next="lift", checkpoint="grasped"),
            State("lift", self.lift, next="return_home"),
            State("return_home", self.return_home, next=DONE, checkpoint="home"),
        ]

    # ---------- 共用 ----------
    def heading_sf(self, ctx, deg):
        return ctx.home_heading + math.radians(float(deg))

    def panda_map(self, ctx):
        x, y = self.params["panda_sf"]
        return ctx.start_frame_to_map(float(x), float(y))

    def arm(self, ctx, pose):
        a1, a2, g = (float(v) for v in pose)
        ctx.log.info("手臂 → %g / %g / %g", a1, a2, g)
        ctx.robot.set_arm(axis1=a1, axis2=a2, gripper=g)

    def yolo(self):
        if not hasattr(self, "_model"):
            try:
                from ultralytics import YOLO
                self._model = YOLO(str(TEAM_DIR / self.params["model"]))
            except Exception as error:      # noqa: BLE001 — 沒有 ultralytics / 權重時照樣跑（記警告）
                self.ctx.log.warning("載入 YOLO 失敗：%s", error)
                self._model = None
        return self._model

    def find_panda(self, ctx, save_name=None):
        """拍照 + YOLO：回傳最有信心的熊貓框 (x1, y1, x2, y2, conf) 或 None；畫框存到 log。"""
        img = ctx.image()
        model = self.yolo()
        if model is None or img is None:
            return None
        r = model.predict(img, conf=float(self.params["detect_conf"]), device=0, verbose=False)[0]
        best = None
        for b in r.boxes:
            c = float(b.conf)
            if best is None or c > best[4]:
                best = (*[float(v) for v in b.xyxy[0]], c)
        if save_name:
            import cv2
            path = ctx.robot.run_dir / "detect" / f"{save_name}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), r.plot())
        return best

    # ---------- 狀態 ----------
    def arm_up(self, ctx, attempt):
        """手臂抬起來，夾爪不擋相機（找熊貓、接近時用）。"""
        self.arm(ctx, self.params["arm_carry_clear"])
        return StepResult.success("手臂抬起")

    def face_panda(self, ctx, attempt):
        """繞 laser 原地轉向熊貓方向（起點貼牆：繞右側轉軸轉會撞牆；繞 laser 轉車身不會碰到）。"""
        target = self.heading_sf(ctx, self.params["face_heading_deg"])
        angle = math.degrees(math.atan2(math.sin(target - ctx.heading), math.cos(target - ctx.heading)))
        if abs(angle) < 2:
            return StepResult.success("已經朝向熊貓")
        return motion.arc_turn(ctx, angle, speed=0.08, laser_radius_m=0.0)

    def detect(self, ctx, attempt):
        """用 YOLO（自己訓練的 panda_sim.pt）在相機畫面找熊貓；找到就微調方向對準。"""
        det = self.find_panda(ctx, f"detect_{attempt}")
        if det is None:
            if self.yolo() is None:
                ctx.log.warning("沒有 YOLO 模型：改用場景已知位置（離線測試用）")
                return StepResult.success("沒有模型，用已知位置")
            return StepResult.failure(Fail.NOT_FOUND, "相機畫面裡沒有熊貓")
        u = (det[0] + det[2]) / 2
        bearing = math.degrees(math.atan((320 - u) / float(self.params["camera_f_px"])))
        ctx.log.info("★ 辨識到熊貓：框 %s 信心 %.2f，方位 %+.1f°（左正）", [round(v) for v in det[:4]], det[4], bearing)
        ctx.memory["panda_det"] = det
        if abs(bearing) > float(self.params["align_tol_deg"]):
            t = motion.turn_by(ctx, bearing)
            ctx.log.info("對準熊貓：%s（空間不夠就不修，爪子張開夠寬）", t.short())
        return StepResult.success(f"辨識到熊貓（信心 {det[4]:.2f}，方位 {bearing:+.1f}°）", bearing_deg=bearing,
                                  conf=det[4])

    def approach(self, ctx, attempt):
        """往前開到 laser 離熊貓 grab_dist_m（距離用 odom + 熊貓已知位置；前方熊貓太矮 LiDAR 看不到）。"""
        px, py = self.panda_map(ctx)
        pose = ctx.pose()
        dist = math.hypot(px - pose.x, py - pose.y)
        go = dist - float(self.params["grab_dist_m"])
        ctx.log.info("離熊貓 %.3f m，往前 %.3f m 停在 %.2f m", dist, go, float(self.params["grab_dist_m"]))
        if go <= 0.01:
            return StepResult.success("已在夾取距離")
        return motion.drive_distance(ctx, go, float(self.params["approach_speed_mps"]), front_stop_m=0.0,
                                     low_obstacle=True)

    def grasp(self, ctx, attempt):
        """照 Unity 手動成功的那串動作夾（logs/20261204_235151_arm_console）：
        先在 100 張開 → 夾一次 → 張開 → 105 → 110 → 95（這幾下會把熊貓撥到兩根爪子中間）→ 往前 1 cm → 在 95 夾緊。"""
        for pose in self.params["arm_grasp_sequence"]:
            self.arm(ctx, pose)
        nudge = float(self.params["grasp_nudge_m"])
        if nudge > 0:
            ctx.log.info("夾之前再往前 %.2f m", nudge)
            motion.drive_distance(ctx, nudge, 0.05, front_stop_m=0.0, low_obstacle=True)
        self.arm(ctx, self.params["arm_close"])
        return StepResult.success("夾爪夾緊")

    def check_held(self, ctx, name):
        """舉起後用相機確認：熊貓在畫面上半部、而且夠大 → 在夾爪上。回傳 True / False / None（看不到）。"""
        det = self.find_panda(ctx, name)
        if det is None:
            ctx.log.warning("舉起後相機沒看到熊貓（無法確認）")
            return None
        x1, y1, x2, y2, c = det
        held = (y2 - y1) >= float(self.params["held_min_h_px"]) and y2 <= float(self.params["held_max_bottom_px"])
        ctx.log.info("舉起後熊貓框 %s（高 %.0f px、底 %.0f）→ %s", [round(v) for v in det[:4]], y2 - y1, y2,
                     "在夾爪上 ✅" if held else "⚠ 看起來還在地上")
        return held

    def lift(self, ctx, attempt):
        """分段舉起（一次抬太多熊貓可能滑掉），用相機確認；沒夾到就放下、往前一點、重夾（最多 regrasp_tries 次）。"""
        for k in range(int(self.params["regrasp_tries"]) + 1):
            for pose in self.params["arm_lift_steps"]:
                self.arm(ctx, pose)
            held = self.check_held(ctx, f"lifted_{k + 1}")
            if held is not False:
                return StepResult.success("熊貓舉起來了" if held else "舉起（相機看不到熊貓，無法確認）",
                                          regrasp=k)
            if k == int(self.params["regrasp_tries"]):
                break
            step = float(self.params["regrasp_step_m"])
            ctx.log.warning("沒夾到：放下重夾（第 %d 次），先往前 %.2f m", k + 1, step)
            self.arm(ctx, self.params["arm_reopen_high"])        # 先在高處張開，避免把熊貓撞倒
            motion.drive_distance(ctx, step, 0.05, front_stop_m=0.0, low_obstacle=True)
            self.grasp(ctx, attempt)
        return StepResult.failure(Fail.EMPTY_GRASP, "重夾後熊貓還在地上")

    def return_home(self, ctx, attempt):
        """倒車回藍色區：用正後方 LiDAR（後牆 y=2）閉迴路停在 home_rear_m。"""
        target = float(self.params["home_rear_m"])
        for i in range(5):
            vals = sorted(ctx.scan().sector_min(175, 185) for _ in range(3))
            rear = vals[1]
            err = rear - target
            ctx.log.info("回起點：正後方 %.3f m（目標 %.3f，差 %+.3f）", rear, target, err)
            if abs(err) <= 0.015:
                return StepResult.success(f"回到藍色區（正後方 {rear:.3f} m）", rear_m=rear)
            r = motion.drive_distance(ctx, -err, float(self.params["return_speed_mps"]) if abs(err) > 0.1 else 0.05)
            if not r.ok and r.reason != Fail.COLLISION:
                return r
        return StepResult.failure(Fail.ERROR, f"倒車回起點沒有對準（正後方 {rear:.3f} m）")
