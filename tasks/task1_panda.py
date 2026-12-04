"""任務 1：辨識熊貓 → 夾起 → 運回藍色起點區（不寫死熊貓位置，全部靠相機）。

流程：
    arm_up → scan（原地轉一圈找熊貓）→ approach（相機估方位 / 距離，邊看邊開）→ grasp（計分點 grasped）
    → lift → return_home（原路返回 + LiDAR 對準出發時的後牆距離，計分點 home）→ DONE

不用場景檔的熊貓座標：
  - 找熊貓：在起點繞 laser 原地轉（起點貼牆，繞右側轉軸轉會撞牆；繞 laser 轉一整圈車身都不會碰牆），
    每轉 scan_step_deg 拍一張用 YOLO 找，找到「估計距離 < scan_accept_m」的熊貓就停；轉完一圈都沒有，就轉回最近那隻
  - 方位 / 距離：YOLO 框 → 相機模型（label_panda.py 擬合，再用 617 個已知距離的框校正）
      方位 = bearing_k × atan((320 − u) / f) + bearing_b          （中位誤差 0.6°）
      距離 = dist_c0 + dist_c1 / tan(俯角 + atan((框底 v − 240) / f)) （框底 = 熊貓腳踩的地面；0.2～0.5 m 中位誤差 3 cm）
  - 回起點：記錄自己的每個動作（轉幾度、開多遠），反過來做一次回到起點，
    最後用 LiDAR 把正後方距離對準「出發時記住的後牆距離」

夾取姿勢（Unity 試出來）：laser 離熊貓 0.36 m → 95/150/100 張開 → 95/150/0 夾緊 → 舉起 60 → 40；
沒夾到就用「撥動版」重夾（100 張開 → 夾 → 張開 → 105 → 110 → 95，Unity 手動成功的順序）。
參數在 config/tasks.yaml 的 tasks.task1。
"""

from __future__ import annotations

import math
import threading
from pathlib import Path

from core import motion
from core.result import Fail, StepResult
from core.task_base import DONE, State, TaskStateMachine

TEAM_DIR = Path(__file__).resolve().parent.parent
W, H = 640, 480


class Task1Panda(TaskStateMachine):
    name = "task1"

    def build_states(self):
        return [
            State("arm_up", self.arm_up, next="scan"),
            State("scan", self.scan, next="approach"),
            State("approach", self.approach, next="grasp"),
            State("grasp", self.grasp, next="lift", checkpoint="grasped"),
            State("lift", self.lift, next="return_home"),
            State("return_home", self.return_home, next=DONE, checkpoint="home"),
        ]

    # ---------- 手臂（背景執行，跟其他事重疊）----------
    def arm(self, ctx, pose):
        a1, a2, g = (float(v) for v in pose)
        ctx.log.info("手臂 → %g / %g / %g", a1, a2, g)
        ctx.robot.set_arm(axis1=a1, axis2=a2, gripper=g)

    def arm_async(self, ctx, pose):
        """手臂指令放到背景（約 5 秒）；用 wait_arm() 等它完成。"""
        self.wait_arm()
        self._arm_thread = threading.Thread(target=self.arm, args=(ctx, pose), daemon=True)
        self._arm_thread.start()

    def wait_arm(self):
        t = getattr(self, "_arm_thread", None)
        if t is not None:
            t.join()
            self._arm_thread = None

    # ---------- YOLO ----------
    def on_start(self, ctx):
        """出發時：手臂抬起（背景，約 5 秒）同時載入 YOLO + GPU 暖機 → 兩件事重疊。
        （不在轉向時載入：載入時 Python 很忙，可能來不及送輪速，車子會被看門狗停下）"""
        ctx.memory["path"] = []          # 記錄自己的動作，回程反過來做
        self.arm_async(ctx, self.params["arm_carry_clear"])
        self._load_yolo()

    def _load_yolo(self):
        try:
            import numpy as np
            from ultralytics import YOLO
            model = YOLO(str(TEAM_DIR / self.params["model"]))
            model.predict(np.zeros((H, W, 3), np.uint8), device=0, verbose=False)   # 暖機
            self._model = model
        except Exception as error:      # noqa: BLE001 — 沒有 ultralytics / 權重：記警告（離線測試可換掉 find_panda）
            self.ctx.log.warning("載入 YOLO 失敗：%s", error)
            self._model = None

    def find_panda(self, ctx, save_name=None):
        """拍照 + YOLO：回傳所有熊貓框 [(x1, y1, x2, y2, conf), ...]（信心高的在前）；畫框存到 log。"""
        img = ctx.image()
        model = getattr(self, "_model", None)
        if model is None or img is None:
            return []
        r = model.predict(img, conf=float(self.params["detect_conf"]), device=0, verbose=False)[0]
        dets = sorted(((*[float(v) for v in b.xyxy[0]], float(b.conf)) for b in r.boxes), key=lambda d: -d[4])
        if save_name:
            import cv2
            path = ctx.robot.run_dir / "detect" / f"{save_name}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), r.plot())
        return dets

    # ---------- 相機模型：框 → 方位、距離 ----------
    def bearing_deg(self, det):
        """框中心 → 方位（°，左正，相對 laser 前方）。"""
        p = self.params
        u = (det[0] + det[2]) / 2
        raw = math.degrees(math.atan((W / 2 - u) / float(p["camera_f_px"])))
        return float(p["bearing_k"]) * raw + float(p["bearing_b"])

    def distance_m(self, det):
        """框底（熊貓腳踩的地面）→ laser 到熊貓的水平距離（m）。框底太高（看不到地面）回傳 None。"""
        p = self.params
        ang = float(p["camera_pitch_rad"]) + math.atan((det[3] - H / 2) / float(p["camera_f_px"]))
        if ang <= 0.05:
            return None
        return float(p["dist_c0"]) + float(p["dist_c1"]) / math.tan(ang)

    def describe(self, det):
        d = self.distance_m(det)
        dist = f"{d:.2f} m" if d is not None else "?"
        return f"框 {[round(v) for v in det[:4]]} 信心 {det[4]:.2f}，方位 {self.bearing_deg(det):+.1f}°，距離 {dist}"

    def nearest(self, dets):
        """多隻熊貓時選最近的（估計距離最小）。回傳 (距離, 框) 或 (None, None)。"""
        scored = [(self.distance_m(d), d) for d in dets]
        scored = [(dist, d) for dist, d in scored if dist is not None]
        return min(scored, key=lambda x: x[0]) if scored else (None, None)

    # ---------- 動作（會記錄下來給回程用）----------
    def spin(self, ctx, angle_deg, tag="approach"):
        """繞 laser 原地轉（車身不會掃到起點的牆）。記錄實際轉角（tag：scan = 找熊貓時的轉向）。"""
        if abs(angle_deg) < 1.0:
            return StepResult.success("不用轉", measured_deg=0.0)
        r = motion.spin_about_laser(ctx, angle_deg, float(self.params["spin_rate_radps"]))
        measured = float(r.data.get("measured_deg", 0.0))
        if abs(measured) > 0.1:
            ctx.memory["path"].append(("spin", measured, tag))
        return r

    def forward(self, ctx, dist_m, speed):
        """直行（前方是矮熊貓，LiDAR 看不到 → 防撞只看前輪前緣）。記錄實際距離。"""
        r = motion.drive_distance(ctx, dist_m, speed, front_stop_m=0.0, low_obstacle=True)
        travelled = float(r.data.get("travelled_m", 0.0)) * (1 if dist_m >= 0 else -1)
        if abs(travelled) > 0.005:
            ctx.memory["path"].append(("drive", travelled, ""))
        return r

    # ---------- 狀態 ----------
    def arm_up(self, ctx, attempt):
        """手臂抬起來，夾爪不擋相機。指令在 on_start 就送了（跟載入 YOLO 重疊），這裡等它完成。"""
        self.wait_arm()
        return StepResult.success("手臂抬起")

    def scan(self, ctx, attempt):
        """原地轉一圈找熊貓：看到「估計距離 < scan_accept_m」的就停；轉完一圈都沒有，轉回最近的那隻。"""
        p = self.params
        step = float(p["scan_step_deg"])
        accept = float(p["scan_accept_m"])
        turned, seen = 0.0, []
        n = int(round(360 / step))
        for k in range(n):
            dist, det = self.nearest(self.find_panda(ctx, f"scan_{k:02d}"))
            if det is not None:
                ctx.log.info("掃描 %+.0f°：%s", turned, self.describe(det))
                seen.append((dist, turned + self.bearing_deg(det)))
                if dist < accept:
                    ctx.log.info("★ 辨識到熊貓（%.2f m 內）：%s", accept, self.describe(det))
                    return StepResult.success(f"辨識到熊貓：{self.describe(det)}", distance_m=dist, conf=det[4])
            else:
                ctx.log.info("掃描 %+.0f°：沒看到熊貓", turned)
            if k < n - 1:
                r = self.spin(ctx, step, tag="scan")
                turned += float(r.data.get("measured_deg", 0.0))
        if not seen:
            return StepResult.failure(Fail.NOT_FOUND, "轉一圈都沒看到熊貓")
        dist, direction = min(seen)
        back = math.degrees(math.atan2(math.sin(math.radians(direction - turned)),
                                       math.cos(math.radians(direction - turned))))
        ctx.log.info("一圈內最近的熊貓 %.2f m，轉 %+.0f° 回去", dist, back)
        self.spin(ctx, back, tag="scan")
        det = self.nearest(self.find_panda(ctx, "scan_pick"))[1]
        if det is None:
            return StepResult.failure(Fail.NOT_FOUND, "轉回去之後沒看到熊貓")
        ctx.log.info("★ 辨識到熊貓：%s", self.describe(det))
        return StepResult.success(f"辨識到熊貓：{self.describe(det)}", distance_m=self.distance_m(det), conf=det[4])

    def approach(self, ctx, attempt):
        """邊看邊開：每一段都重新辨識，修方位、估距離。
        - 遠的時候只開到「夾取距離 + final_leg_m」就停下來重新量（遠處估計誤差較大）
        - 剩不到 final_leg_m（近距離估計準，中位誤差 3 cm）就一次開到 grab_dist_m
        - 太近時熊貓的腳可能掉出畫面底部：用「上一次估計 − odom 已走的距離」算剩下多少"""
        p = self.params
        grab = float(p["grab_dist_m"])
        final = float(p["final_leg_m"])
        last = None                                   # (估計距離, 當時的 odom 位置)
        for k in range(int(p["approach_max_legs"])):
            dist, det = self.nearest(self.find_panda(ctx, f"approach_{attempt}_{k}"))
            pose = ctx.pose()
            if det is None:
                if last is None:
                    return StepResult.failure(Fail.NOT_FOUND, "接近途中看不到熊貓")
                moved = math.hypot(pose.x - last[1].x, pose.y - last[1].y)
                dist = last[0] - moved
                ctx.log.info("接近第 %d 段：看不到熊貓（太近、腳出畫面）→ 用上次估計 − 已走 = %.2f m", k + 1, dist)
                bearing = 0.0
            else:
                bearing = self.bearing_deg(det)
                ctx.log.info("接近第 %d 段：%s", k + 1, self.describe(det))
                last = (dist, pose)
                if abs(bearing) > float(p["align_tol_deg"]):
                    self.spin(ctx, bearing)
                    continue                           # 轉完重新量
            go = dist - grab
            if go <= 0.015:
                return StepResult.success(f"到達夾取距離（估計 {dist:.2f} m）", distance_m=dist)
            if go <= final + 0.02:
                self.forward(ctx, go, float(p["approach_speed_mps"]))
                return StepResult.success(f"到達夾取距離（最後一段 {go:.2f} m）", distance_m=grab)
            self.forward(ctx, go - final, float(p["approach_speed_mps"]))   # 先開到 grab + final 再量
        return StepResult.failure(Fail.TIMEOUT, f"接近 {p['approach_max_legs']} 段還沒到")

    def grasp(self, ctx, attempt, safe=False):
        """夾取。預設「快速版」：直接在 95 張開 → 夾緊（2 個手臂動作）。
        safe=True（重夾時用）：Unity 手動成功的撥動順序，比較穩但多 25 秒。"""
        seq = self.params["arm_grasp_sequence_safe" if safe else "arm_grasp_sequence"]
        ctx.log.info("夾取（%s，%d 個手臂動作）", "穩定版" if safe else "快速版", len(seq) + 1)
        for pose in seq:
            self.arm(ctx, pose)
        nudge = float(self.params["grasp_nudge_m"])
        if nudge > 0:
            self.forward(ctx, nudge, 0.05)
        self.arm(ctx, self.params["arm_close"])
        return StepResult.success("夾爪夾緊")

    def check_held(self, ctx, name):
        """舉起後：相機裡還看得到「在地上、就在車前」的熊貓 → 沒夾到；
        看不到熊貓（被舉到畫面上方）或只看到遠處別隻 → 夾到了。"""
        dets = self.find_panda(ctx, name)
        # 「還在地上」= 估計距離跟夾取距離差不多（遠處別隻熊貓、被舉起來的熊貓都不算）
        near = float(self.params["grab_dist_m"]) + float(self.params["held_ground_margin_m"])
        on_ground = [d for d in dets if (self.distance_m(d) or 99) < near]
        if on_ground:
            ctx.log.info("舉起後地上還有熊貓：%s → ⚠ 沒夾到", self.describe(on_ground[0]))
            return False
        ctx.log.info("舉起後地上沒有熊貓（%s）→ 夾到了 ✅", f"畫面裡 {len(dets)} 個框" if dets else "畫面裡看不到")
        return True

    def lift(self, ctx, attempt):
        """分段舉起，用相機確認；沒夾到就放下、往前一點、用穩定版重夾（最多 regrasp_tries 次）。"""
        p = self.params
        for k in range(int(p["regrasp_tries"]) + 1):
            for pose in p["arm_lift_steps"]:
                self.arm(ctx, pose)
            if self.check_held(ctx, f"lifted_{k + 1}"):
                return StepResult.success("熊貓舉起來了", regrasp=k)
            if k == int(p["regrasp_tries"]):
                break
            ctx.log.warning("沒夾到：放下重夾（第 %d 次），先往前 %.2f m", k + 1, float(p["regrasp_step_m"]))
            self.arm(ctx, p["arm_reopen_high"])
            self.forward(ctx, float(p["regrasp_step_m"]), 0.05)
            self.grasp(ctx, attempt, safe=True)
        return StepResult.failure(Fail.EMPTY_GRASP, "重夾後熊貓還在地上")

    def return_home(self, ctx, attempt):
        """原路返回 + 停進藍色區：
        1. 把接近熊貓時的動作反過來做（倒車、反方向轉），回到掃描的位置（起點）
           （找熊貓時的掃描轉向不用反過來，最後直接轉到要的朝向）
        2. 繞 laser 轉到 final_heading_deg（起點座標系）：讓舉在車頭前的熊貓落在藍色區裡
           （朝出發方向的話熊貓會在藍色區外；這是「起點區的形狀」，不是熊貓位置）
        3. 用正後方 LiDAR 倒車到 final_rear_m"""
        p = self.params
        path = ctx.memory.get("path", [])
        ctx.log.info("原路返回：%s", " → ".join(f"{k} {v:+.2f}{'（掃描，不反轉）' if t == 'scan' else ''}"
                                              for k, v, t in reversed(path)))
        while path:
            kind, value, tag = path.pop()
            if tag == "scan":
                continue
            if kind == "drive":
                # 倒回剛剛待過的位置：後方安全距離可以放小（起點後牆很近）
                r = motion.drive_distance(ctx, -value, float(p["return_speed_mps"]),
                                          rear_stop_m=float(p["return_rear_stop_m"]))
            else:
                r = motion.spin_about_laser(ctx, -value, float(p["spin_rate_radps"]))
            if not r.ok:
                ctx.log.warning("返回時 %s %+.2f 沒完成：%s（繼續）", kind, -value, r.short())
        target = ctx.home_heading + math.radians(float(p["final_heading_deg"]))
        angle = math.degrees(math.atan2(math.sin(target - ctx.heading), math.cos(target - ctx.heading)))
        ctx.log.info("轉到停車朝向（起點座標 %+.0f°）：轉 %+.1f°", float(p["final_heading_deg"]), angle)
        if abs(angle) > 1.5:
            motion.spin_about_laser(ctx, angle, float(p["spin_rate_radps"]))
        want = float(p["final_rear_m"])
        rear = want
        for _ in range(4):
            rear = sorted(ctx.scan().sector_min(175, 185) for _ in range(3))[1]
            err = rear - want
            ctx.log.info("停進藍色區：正後方 %.3f m（目標 %.3f，差 %+.3f）", rear, want, err)
            if abs(err) <= 0.015:
                break
            motion.drive_distance(ctx, -err, 0.05, rear_stop_m=float(p["return_rear_stop_m"]))
        return StepResult.success(f"回到藍色區（正後方 {rear:.3f} m）", rear_m=rear)
