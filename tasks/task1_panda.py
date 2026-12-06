"""任務 1：辨識熊貓 → 夾起 → 運回藍色起點區（不寫死熊貓位置，全部靠相機）。

流程：
    arm_up → scan（原地轉一圈找熊貓）→ approach（相機估方位 / 距離，邊看邊開）→ grasp（計分點 grasped）
    → lift → return_home（原路返回 + LiDAR 停進藍色區，計分點 home）→ release（放下）
    → 還要抓（max_pandas、時間夠）就回到 scan 找下一隻，否則 DONE

連續抓多隻（實體比賽：每抓起一隻 +5、運回再 +5）：
  - 放下後記住熊貓的位置（「已送回清單」）；掃描時跳過「在藍色區裡」或「靠近已送回位置」的熊貓
  - 只去「直線路徑不會撞到障礙物」的熊貓（障礙物 = 場地資訊的骰子、橋外框，加上車寬）
  - 剩下的時間不夠一趟（trip_budget_s）就不出發；max_pandas: 0 = 不限隻數，掃不到可以抓的就結束
  - 顏色（skip_colors）：模擬的熊貓長得一樣，差別是底下的板子（藍 / 橘）→ 用 HSV 數框下方板子的顏色（pad_color）。
    遠處看不出來就先當可以抓，靠近看出是不抓的顏色 → 回 scan 選下一隻

不用場景檔的熊貓座標：
  - 找熊貓：在起點繞 laser 原地轉（起點貼牆，繞右側轉軸轉會撞牆；繞 laser 往左轉 90° 車身不會碰牆，再多會擦到右牆），
    每轉 scan_step_deg 拍一張用 YOLO（scan_imgsz 高解析度，遠處也認得出）找，往左掃 scan_sweep_deg（不提早停），
    把看到的熊貓都記成地圖位置清單（重複看到的合併），再「由近到遠」一隻一隻去；
    送回一隻後直接從清單選下一隻（轉向它記下的位置），清單用完才再掃一圈。接近時只認離記下位置近的那隻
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
            State("return_home", self.return_home, next="release", checkpoint="home"),
            State("release", self.release, next=DONE),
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
        import time
        ctx.memory["path"] = []          # 記錄自己的動作，回程反過來做
        ctx.memory["delivered"] = []     # 已送回的熊貓位置（地圖座標，m）
        self._t0 = time.monotonic()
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

    def find_panda(self, ctx, save_name=None, far=False):
        """拍照 + YOLO：回傳所有熊貓框 [(x1, y1, x2, y2, conf), ...]（信心高的在前）；畫框存到 log。
        far=True（掃描時）：較低信心門檻，640 和較高解析度（scan_imgsz）各跑一次再合併：
        高解析度認得出遠處（2 m 外只有十幾個像素）的熊貓，但近處（0.5 m、框很大）反而常漏掉
        （2026-12-07 巡視：0.5 m 的熊貓 640 信心 0.70、1280 沒認出來）。"""
        img = ctx.image()
        model = getattr(self, "_model", None)
        if model is None or img is None:
            return []
        p = self.params
        conf = float(p["scan_conf" if far else "detect_conf"])
        sizes = [640, int(p["scan_imgsz"])] if far else [640]
        dets = []
        for sz in sizes:
            r = model.predict(img, conf=conf, imgsz=sz, device=0, verbose=False)[0]
            for b in r.boxes:
                d = (*[float(v) for v in b.xyxy[0]], float(b.conf))
                # 兩種解析度框到同一隻（重疊 IoU > 0.5）→ 留信心高的
                same = [k for k, e in enumerate(dets) if _iou(d, e) > 0.5]
                if not same:
                    dets.append(d)
                elif d[4] > dets[same[0]][4]:
                    dets[same[0]] = d
        dets.sort(key=lambda d: -d[4])
        hues = p.get("color_hues") or {}
        if hues:                                       # 每個框加上第 6 個值：底下板子的顏色（看不出來 = None）
            dets = [(*d, pad_color(img, d, hues, float(p.get("color_min_frac", 0.05)))[0]) for d in dets]
        if save_name:
            import cv2
            path = ctx.robot.run_dir / "detect" / f"{save_name}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            vis = img.copy()                           # 自己畫合併後的框（兩種解析度的結果）
            for d in dets:
                x1, y1, x2, y2 = (int(v) for v in d[:4])
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(vis, f"panda {d[4]:.2f}", (x1, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            cv2.imwrite(str(path), vis)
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
        color = det_color(det)
        tail = f"，{color}" if color else ""
        return f"框 {[round(v) for v in det[:4]]} 信心 {det[4]:.2f}，方位 {self.bearing_deg(det):+.1f}°，距離 {dist}{tail}"

    def color_skipped(self, color):
        """這個顏色要不要跳過（skip_colors，例如 [orange]：實體比賽如果規定各抓各的顏色）。"""
        return color is not None and color in (self.params.get("skip_colors") or [])

    def limit_reached(self, n):
        """已經送回 n 隻，到 max_pandas 了嗎？max_pandas: 0 = 不限隻數（只看時間）。"""
        m = int(self.params["max_pandas"])
        return m > 0 and n >= m

    def drop_slots_left(self, ctx):
        """藍色區還有幾個放熊貓的位置（drop_headings_deg 每個朝向一個位置；用完了下一隻就夾著不放、結束）。"""
        dropped = sum(1 for d in ctx.memory.get("delivered", []) if d)
        return len(self.params["drop_headings_deg"]) - dropped

    def time_left(self):
        import time
        return float(self.cfg.get("task_timeout_sec", 600)) - (time.monotonic() - self._t0)

    def panda_position(self, ctx, det):
        """框 → 熊貓在地圖上的位置（目前位姿 + 方位 + 距離）。"""
        dist = self.distance_m(det)
        pose = ctx.pose()
        if dist is None or pose is None:
            return None
        h = pose.yaw + math.radians(self.bearing_deg(det))
        return pose.x + dist * math.cos(h), pose.y + dist * math.sin(h)

    def skip_reason(self, ctx, det, check_path=True):
        """這隻熊貓要不要跳過：在藍色區裡 / 已送回 / 直線路徑會撞到障礙物 → 回傳原因，否則 None。"""
        if self.color_skipped(det_color(det)):
            return f"顏色 {det_color(det)} 不抓（skip_colors）"
        pos = self.panda_position(ctx, det)
        if pos is None:
            return "看不到腳，距離不明"
        return self.position_skip_reason(ctx, pos, check_path)

    def position_skip_reason(self, ctx, pos, check_path=True):
        """以地圖位置判斷要不要跳過（掃描清單也用這個）。"""
        x, y = pos
        field = self.cfg.get("field_task2_3", {})
        zone = field.get("blue_zone")
        if zone:
            x0, x1, y0, y1 = (float(v) for v in zone)
            m = float(self.params["zone_margin_m"])
            if x0 - m <= x <= x1 + m and y0 - m <= y <= y1 + m:
                return "已經在藍色區裡"
        delivered = [d for d in ctx.memory.get("delivered", []) if d]
        for dx, dy in delivered:
            if math.hypot(x - dx, y - dy) < float(self.params["delivered_radius_m"]):
                return "已送回的熊貓"
        for rx, ry, color in ctx.memory.get("rejected", []):
            if math.hypot(x - rx, y - ry) <= float(self.params["target_match_m"]):
                return f"之前靠近看過是 {color}，不抓"
        if not check_path:
            return None
        pose = ctx.pose()
        pad = float(self.params["path_clearance_m"])
        for dx, dy in delivered:                       # 已送回的熊貓也是障礙物（LiDAR 看不到，太矮）
            # 只算「路徑前方」的：投影在路徑起點之後（剛放下的熊貓就在車旁，路徑起點一定很近它）
            vx, vy = x - pose.x, y - pose.y
            L2 = vx * vx + vy * vy
            t = ((dx - pose.x) * vx + (dy - pose.y) * vy) / L2 if L2 > 1e-6 else 0.0
            if t <= 0.0:
                continue
            t = min(t, 1.0)
            if math.hypot(pose.x + t * vx - dx, pose.y + t * vy - dy) < pad + 0.05:
                return "直線路徑會撞到已送回的熊貓"
        for name, box in (field.get("obstacles") or {}).items():
            if _segment_hits_box(pose.x, pose.y, x, y, box, pad):
                return f"直線路徑會撞到 {name}"
        if field.get("bridge") and _segment_hits_box(pose.x, pose.y, x, y, field["bridge"], pad):
            return "直線路徑會撞到橋"
        return None

    def nearest(self, dets, ctx=None, check_path=True):
        """選要去的熊貓：有記下的目標位置（ctx.memory["target_pos"]）→ 選估計位置最接近它的；
        否則選最近、而且可以去的。回傳 (距離, 框) 或 (None, None)。"""
        scored = []
        target = ctx.memory.get("target_pos") if ctx is not None else None
        for d in dets:
            dist = self.distance_m(d)
            if dist is None:
                continue
            if ctx is not None:
                why = self.skip_reason(ctx, d, check_path)
                if why:
                    ctx.log.info("  跳過熊貓（%s）：%s", why, self.describe(d))
                    pos = self.panda_position(ctx, d) if self.color_skipped(det_color(d)) else None
                    if pos is not None:
                        # 遠處看不出顏色、靠近才看出是不抓的顏色：把清單裡那隻標上顏色，之後不再選它
                        self.add_target(ctx, pos, det_color(d))
                        if target is not None and math.hypot(pos[0] - target[0], pos[1] - target[1]) \
                                <= float(self.params["target_match_m"]):
                            self.mark_color(ctx, target, det_color(d))
                            ctx.memory["target_rejected"] = det_color(d)
                    continue
                if target is not None:
                    pos = self.panda_position(ctx, d)
                    gap = math.hypot(pos[0] - target[0], pos[1] - target[1])
                    if gap > float(self.params["target_match_m"]):
                        ctx.log.info("  不是目標那隻（離記下的位置 %.2f m）→ 記進清單：%s", gap, self.describe(d))
                        # 接近途中看到別隻也記下來：起點掃描時可能被前面那隻擋住（藍、橘在同一直線上）
                        self.add_target(ctx, pos)
                        continue
                    scored.append((gap, dist, d))
                    continue
            scored.append((dist, dist, d))
        if not scored:
            return None, None
        _, dist, det = min(scored, key=lambda x: x[0])
        return dist, det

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
        """選下一隻要抓的熊貓：
        1. 清單（ctx.memory["targets"]）裡還有可以去的 → 直接轉向最近那隻（不用再掃一圈）
        2. 清單空了 → 原地往左掃 scan_sweep_deg（不提早停），把看到的熊貓都記成地圖位置（重複看到的合併），
           再選「最近、可以直線到達、不在藍色區、還沒送回」的那隻
        轉向它之後，把它的位置記成 target_pos，接近時用來確認是同一隻。"""
        p = self.params
        targets = ctx.memory.setdefault("targets", [])
        ctx.memory.pop("target_rejected", None)
        pick = self.pick_target(ctx, targets)
        if pick is None and any(k == "drive" for k, _v, _t in ctx.memory.get("path", [])):
            # 半路排除了目標（例如不抓的顏色）、清單也空了：不在起點，先原路退回再掃（在場地中間掃會擦牆）
            ctx.log.info("不在起點 → 先原路退回，再重新掃描")
            self.retrace(ctx, include_scan=True)
        if pick is None:
            sweep = float(p["scan_sweep_deg"])
            ctx.log.info("清單裡沒有可以去的熊貓 → 原地往左掃 %.0f°", sweep)
            targets.clear()
            if ctx.memory.get("delivered"):
                # 第二趟以後：現在朝向放熊貓的角落。照原路轉回停車朝向、再轉回起點朝向（都是走過的弧線，不會擦牆）
                for rel in (float(p["final_heading_deg"]), 0.0):
                    want = ctx.home_heading + math.radians(rel)
                    self.spin(ctx, math.degrees(math.atan2(math.sin(want - ctx.heading), math.cos(want - ctx.heading))),
                              tag="scan")
            step = float(p["scan_step_deg"])
            # 拍 n 張：0°、step、…、sweep（不是一整圈：起點貼牆，牆那一側沒有熊貓，
            # 而且往左轉超過約 110° 車尾角會擦到右牆——離線模擬實測）
            n = int(round(sweep / step)) + 1 if sweep < 360 else int(round(360 / step))
            for k in range(n):
                for d in self.find_panda(ctx, f"scan_r{len(ctx.memory['delivered'])}_{k:02d}", far=True):
                    pos = self.panda_position(ctx, d)
                    if pos is not None:
                        self.add_target(ctx, pos, det_color(d))
                if k < n - 1:
                    self.spin(ctx, step, tag="scan")
            pick = self.pick_target(ctx, targets)
        if pick is None:
            if ctx.memory.get("delivered"):
                # 已經送回至少一隻（max_pandas: 0 不限隻數時，最後一定走到這裡）→ 正常結束（車在藍色區）
                return StepResult.success(f"沒有其他可以抓的熊貓，共送回 {len(ctx.memory['delivered'])} 隻",
                                          next_state=DONE)
            return StepResult.failure(Fail.NOT_FOUND, "掃描範圍內沒有可以去的熊貓")
        dist, pos = pick
        pose = ctx.pose()
        want = math.atan2(pos[1] - pose.y, pos[0] - pose.x)
        angle = math.degrees(math.atan2(math.sin(want - ctx.heading), math.cos(want - ctx.heading)))
        ctx.log.info("★ 選最近的熊貓：地圖 (%.2f, %.2f)、%.2f m → 轉 %+.0f°", pos[0], pos[1], dist, angle)
        self.spin(ctx, angle, tag="scan")
        ctx.memory["target_pos"] = pos
        det = self.nearest(self.find_panda(ctx, "scan_pick", far=True), ctx, check_path=False)[1]
        if det is None:
            ctx.log.warning("轉過去之後沒認出來（遠處小），照清單位置繼續接近")
            return StepResult.success(f"選定熊貓 ({pos[0]:.2f}, {pos[1]:.2f})（暫時沒認出來）", distance_m=dist)
        ctx.log.info("★ 辨識到熊貓：%s", self.describe(det))
        return StepResult.success(f"辨識到熊貓：{self.describe(det)}", distance_m=self.distance_m(det), conf=det[4])

    def add_target(self, ctx, pos, color=None):
        """把一隻熊貓的地圖位置加進清單；離已記下的某隻夠近（merge_radius_m）就當同一隻，位置取平均。
        color：這次看到的板子顏色（看不出來 = None），每隻記票數，用最多票的顏色判斷要不要跳過。"""
        targets = ctx.memory.setdefault("targets", [])
        for t in targets:
            if math.hypot(t["pos"][0] - pos[0], t["pos"][1] - pos[1]) < float(self.params["merge_radius_m"]):
                w = t["n"]
                t["pos"] = ((t["pos"][0] * w + pos[0]) / (w + 1), (t["pos"][1] * w + pos[1]) / (w + 1))
                t["n"] += 1
                if color:
                    t.setdefault("colors", {})[color] = t.get("colors", {}).get(color, 0) + 1
                return
        targets.append({"pos": pos, "n": 1, "colors": {color: 1} if color else {}})

    def mark_color(self, ctx, pos, color):
        """近距離看清楚顏色：清單裡 target_match_m 內的熊貓都標成這個顏色（近距離比遠處的票準）。
        不抓的顏色另外記在 ctx.memory["rejected"]（重掃會清空清單，但這個不清，才不會又跑回去看同一隻）。"""
        if self.color_skipped(color):
            ctx.memory.setdefault("rejected", []).append((pos[0], pos[1], color))
        for t in ctx.memory.get("targets", []):
            if math.hypot(t["pos"][0] - pos[0], t["pos"][1] - pos[1]) <= float(self.params["target_match_m"]):
                t["colors"] = {color: 999}

    @staticmethod
    def target_color(t):
        colors = t.get("colors") or {}
        return max(colors, key=colors.get) if colors else None

    def pick_target(self, ctx, targets):
        """清單裡最近、可以去的熊貓 → (距離, 位置) 或 None；順便把清單印出來。"""
        pose = ctx.pose()
        best = None
        for t in targets:
            pos = t["pos"]
            dist = math.hypot(pos[0] - pose.x, pos[1] - pose.y)
            color = self.target_color(t)
            why = f"顏色 {color} 不抓" if self.color_skipped(color) else self.position_skip_reason(ctx, pos)
            ctx.log.info("  清單：熊貓 (%.2f, %.2f) 看到 %d 次、%.2f m、%s → %s", pos[0], pos[1], t["n"], dist,
                         color or "顏色不明", why or "可以去")
            if why is None and (best is None or dist < best[0]):
                best = (dist, pos)
        return best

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
            dist, det = self.nearest(self.find_panda(ctx, f"approach_{attempt}_{k}", far=k == 0), ctx,
                                     check_path=False)
            rejected = ctx.memory.pop("target_rejected", None)
            if rejected:
                ctx.memory.pop("target_pos", None)
                ctx.log.info("★ 靠近才看出目標是 %s（skip_colors）→ 回去選下一隻", rejected)
                return StepResult.success(f"目標是 {rejected}，不抓", next_state="scan")
            pose = ctx.pose()
            if det is not None:
                ctx.memory["target_pos"] = self.panda_position(ctx, det)    # 越近估得越準，更新目標位置
            if det is None and last is None and ctx.memory.get("target_pos"):
                tx, ty = ctx.memory["target_pos"]
                last = (math.hypot(tx - pose.x, ty - pose.y), pose)        # 遠處沒認出來：先用清單位置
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

    def retrace(self, ctx, include_scan=False):
        """把記錄的動作反過來做一次（倒車、反方向轉），回到這一趟出發的位置。
        include_scan=False（送熊貓回家）：找熊貓時的掃描轉向不反轉，之後直接轉到要的朝向；
        include_scan=True（半路排除目標、回去重掃）：連掃描轉向也反轉，朝向回到這一趟出發時（重掃的轉向才是走過的安全弧線）。"""
        p = self.params
        path = ctx.memory.get("path", [])
        ctx.log.info("原路返回：%s", " → ".join(
            f"{k} {v:+.2f}{'（掃描，不反轉）' if t == 'scan' and not include_scan else ''}" for k, v, t in reversed(path)))
        while path:
            kind, value, tag = path.pop()
            if tag == "scan" and not include_scan:
                continue
            if kind == "drive":
                # 倒回剛剛待過的位置：後方安全距離可以放小（起點後牆很近）
                r = motion.drive_distance(ctx, -value, float(p["return_speed_mps"]),
                                          rear_stop_m=float(p["return_rear_stop_m"]))
            else:
                r = motion.spin_about_laser(ctx, -value, float(p["spin_rate_radps"]))
            if not r.ok:
                ctx.log.warning("返回時 %s %+.2f 沒完成：%s（繼續）", kind, -value, r.short())

    def return_home(self, ctx, attempt):
        """原路返回 + 停進藍色區：
        1. 把接近熊貓時的動作反過來做（倒車、反方向轉），回到掃描的位置（起點）
           （找熊貓時的掃描轉向不用反過來，最後直接轉到要的朝向）
        2. 繞 laser 轉到 final_heading_deg（起點座標系）：讓舉在車頭前的熊貓落在藍色區裡
           （朝出發方向的話熊貓會在藍色區外；這是「起點區的形狀」，不是熊貓位置）
        3. 用正後方 LiDAR 倒車到 final_rear_m"""
        p = self.params
        self.retrace(ctx)
        target = ctx.home_heading + math.radians(float(p["final_heading_deg"]))
        angle = math.degrees(math.atan2(math.sin(target - ctx.heading), math.cos(target - ctx.heading)))
        ctx.log.info("轉到停車朝向（起點座標 %+.0f°）：轉 %+.1f°", float(p["final_heading_deg"]), angle)
        if abs(angle) > 1.5:
            motion.spin_about_laser(ctx, angle, float(p["spin_rate_radps"]))
        # 最後一隻：停 final_rear_m（熊貓穩穩落在藍色區）；還要再出發：停 final_rear_continue_m
        #   （在這裡繞 laser 轉時車尾角離 laser 0.33 m，太靠後牆會擦到）
        n = len(ctx.memory.get("delivered", [])) + 1
        more = (not self.limit_reached(n) and self.time_left() >= float(p["trip_budget_s"])
                and self.drop_slots_left(ctx) > 0)                          # 還要再出發？
        want = float(p["final_rear_continue_m" if more else "final_rear_m"])
        rear = want
        for _ in range(4):
            rear = sorted(ctx.scan().sector_min(175, 185) for _ in range(3))[1]
            err = rear - want
            ctx.log.info("停進藍色區：正後方 %.3f m（目標 %.3f，差 %+.3f）", rear, want, err)
            if abs(err) <= 0.015:
                break
            motion.drive_distance(ctx, -err, 0.05, rear_stop_m=float(p["return_rear_stop_m"]))
        return StepResult.success(f"回到藍色區（正後方 {rear:.3f} m）", rear_m=rear)

    def release(self, ctx, attempt):
        """送回一隻。還要抓、時間也夠：轉向藍色區角落放下（離開下一趟的路線）→ 記住位置 → 回到 scan；
        否則（最後一隻）：夾著不放，結束（跟只抓一隻時一樣）。"""
        p = self.params
        n = len(ctx.memory["delivered"]) + 1
        left = self.time_left()
        elapsed = float(self.cfg.get("task_timeout_sec", 600)) - left
        ctx.log.info("★ 送回第 %d 隻熊貓，已用 %.0f 秒、剩 %.0f 秒", n, elapsed, left)
        tp = ctx.memory.pop("target_pos", None)
        if tp is not None:                             # 從清單拿掉剛抓的那隻
            ctx.memory["targets"] = [t for t in ctx.memory.get("targets", [])
                                     if math.hypot(t["pos"][0] - tp[0], t["pos"][1] - tp[1]) > float(p["target_match_m"])]
        slots = self.drop_slots_left(ctx)
        if self.limit_reached(n) or left < float(p["trip_budget_s"]) or slots <= 0:
            ctx.memory["delivered"].append(None)
            why = ("達到 max_pandas" if self.limit_reached(n) else
                   f"剩 {left:.0f} 秒不夠再跑一趟" if left < float(p["trip_budget_s"]) else "藍色區放滿了")
            return StepResult.success(f"送回 {n} 隻（{why}），夾著停在藍色區", delivered=n)
        # 轉向藍色區裡還空著的位置（起點座標 drop_headings_deg，一隻一個朝向）再放下，熊貓就不會擋在下一趟的路上、
        #   也不會疊在上一隻上面（2026-12-05 Unity：兩隻放同一個位置，轉向時把熊貓推出藍色區）
        slot = len(p["drop_headings_deg"]) - slots
        target = ctx.home_heading + math.radians(float(p["drop_headings_deg"][slot]))
        angle = math.degrees(math.atan2(math.sin(target - ctx.heading), math.cos(target - ctx.heading)))
        motion.spin_about_laser(ctx, angle, float(p["spin_rate_radps"]))
        for pose in p["arm_release_sequence"]:
            self.arm(ctx, pose)
        me = ctx.pose()
        off = float(p["drop_offset_m"])
        drop = (me.x + off * math.cos(me.yaw), me.y + off * math.sin(me.yaw))
        ctx.memory["delivered"].append(drop)
        # 放下後先往後退：熊貓在 laser 前 0.27 m，車頭角落離 laser 約 0.30 m，
        #   直接原地轉會掃到剛放下的熊貓、把它推出藍色區（2026-12-05 Unity 實際發生）
        back = float(p["drop_backoff_m"])
        if back > 0:
            r = motion.drive_distance(ctx, -back, 0.1, rear_stop_m=float(p["return_rear_stop_m"]))
            ctx.log.info("放下後退開 %.2f m：%s", back, r.short())
        ctx.memory["path"] = []                       # 下一趟從這裡重新記錄（退開的位置；退開這段不反轉）
        ctx.log.info("放下熊貓（地圖約 (%.2f, %.2f)），繼續找下一隻", *drop)
        return StepResult.success(f"送回 {n} 隻並放下，找下一隻", delivered=n, next_state="scan")


def _segment_hits_box(x1, y1, x2, y2, box, pad):
    """線段 (x1,y1)→(x2,y2) 會不會碰到矩形 box=[x0,x1,y0,y1]（外擴 pad）。取樣檢查，夠用。"""
    bx0, bx1, by0, by1 = (float(v) for v in box)
    bx0, bx1, by0, by1 = bx0 - pad, bx1 + pad, by0 - pad, by1 + pad
    n = max(2, int(math.hypot(x2 - x1, y2 - y1) / 0.02))
    for i in range(n + 1):
        t = i / n
        x, y = x1 + (x2 - x1) * t, y1 + (y2 - y1) * t
        if bx0 <= x <= bx1 and by0 <= y <= by1:
            return True
    return False


def _iou(a, b):
    """兩個框 (x1, y1, x2, y2, ...) 的重疊比例（交集 / 聯集）。"""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def det_color(det):
    """框的第 6 個值是顏色（find_panda 算的）；離線測試的假框只有 5 個值 → None。"""
    return det[5] if len(det) > 5 else None


def pad_color(img, det, color_hues, min_frac=0.05, min_sat=90, min_val=70):
    """熊貓「顏色」：模擬裡熊貓長得一樣，差別是底下的板子（藍 / 橘）。
    取框底下方一條（板子）和框兩側一點，換成 HSV，數每種顏色的像素（草地綠色不算）。
    color_hues = {"orange": [5, 25], "blue": [95, 125]}（OpenCV 色相 0～180）。
    回傳 (顏色名稱 或 None, {顏色: 比例})；最多的不到 min_frac、或沒有明顯多過第二名（3 倍）→ None（看不出來 → 不跳過）。
    實測（2026-12-05 三次 log）：近距離（1 m 內）藍 0.79～0.98、橘 0.64～0.80，另一色 ≤ 0.01；
    2.2 m 外的橘板只剩一條線，橘 0.03～0.24、藍 0（遠處常看不出來，靠近再判斷）。"""
    import cv2
    import numpy as np
    x1, y1, x2, y2 = (float(v) for v in det[:4])
    w, h = max(x2 - x1, 4.0), max(y2 - y1, 4.0)
    # 板子在熊貓腳下，比熊貓寬：往下 0.25 框高、往左右各外擴 0.4 框寬（框底往上 0.1 框高也算，板子前緣常被框住）
    c0, c1 = int(max(0, x1 - 0.4 * w)), int(min(img.shape[1], x2 + 0.4 * w))
    r0, r1 = int(max(0, y2 - 0.1 * h)), int(min(img.shape[0], y2 + 0.25 * h + 2))
    if c1 - c0 < 2 or r1 - r0 < 2:
        return None, {}
    hsv = cv2.cvtColor(img[r0:r1, c0:c1], cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    vivid = (sat >= min_sat) & (val >= min_val)
    total = hue.size
    fracs = {}
    for name, (lo, hi) in color_hues.items():
        fracs[name] = float(np.count_nonzero(vivid & (hue >= lo) & (hue <= hi))) / total
    ranked = sorted(fracs.values(), reverse=True)
    best = max(fracs, key=fracs.get) if fracs else None
    if best is None or fracs[best] < min_frac or (len(ranked) > 1 and ranked[0] < 3 * ranked[1]):
        return None, fracs
    return best, fracs
