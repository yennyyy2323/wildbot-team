"""任務 2：自主上橋 → 過橋 → 下橋 → 回起點。

目前完成：
    leave_start → go_to_ramp → face_ramp → climb（計分點 on_bridge）
    → cross_descend（計分點 off_bridge）
    → u_approach → u_turn_east → u_east → u_arc（迴轉，結束時朝 +y、在通道中線上）
    → lane（沿下牆通道開到藍色區前）→ park（停進藍色區，計分點 home）→ DONE

參數在 config/tasks.yaml 的 tasks.task2（⚠ 橋的入口 / 方向待俯視截圖確認）。
座標用「起點座標系」：x = 出發時車頭方向，y = 出發時的左方（m），由 ctx.start_frame_to_map() 換算。

每個步驟都可以重複執行（重試時從「目前位置」重新計算剩下的量），不會因為重試而多走。
"""

from __future__ import annotations

import math

from core import motion
from core.perception import wall_distance
from robot import wrap_rad
from core.result import Fail, StepResult
from core.task_base import DONE, State, TaskStateMachine


class Task2Bridge(TaskStateMachine):
    name = "task2"

    def build_states(self):
        return [
            State("leave_start", self.leave_start, next="go_to_ramp"),
            State("go_to_ramp", self.go_to_ramp, next="face_ramp"),
            State("face_ramp", self.face_ramp, next="climb"),
            State("climb", self.climb, next="cross_descend", checkpoint="on_bridge"),
            State("cross_descend", self.cross_descend, next="u_approach", checkpoint="off_bridge"),
            State("u_approach", self.u_approach, next="u_turn_east"),
            State("u_turn_east", self.u_turn_east, next="u_east"),
            State("u_east", self.u_east, next="u_arc"),
            State("u_arc", self.u_arc, next="lane"),
            State("lane", self.lane, next="park"),
            State("park", self.park, next=DONE, checkpoint="home"),
        ]

    # ---------- 共用 ----------
    def ramp_heading(self, ctx):
        return ctx.home_heading + math.radians(float(self.params["ramp_heading_deg"]))

    def ramp_entry_map(self, ctx):
        x, y = self.params["ramp_entry"]
        return ctx.start_frame_to_map(float(x), float(y))

    def on_start(self, ctx):
        # realign 恢復動作：轉回上坡方向
        ctx.memory["realign_ref"] = lambda c: motion.turn_to_heading(c, self.ramp_heading(c))
        entry = self.ramp_entry_map(ctx)
        ctx.log.info("任務 2 參數：離開起點 %.2f m；坡道對準點（起點座標）%s → 地圖 (%.2f, %.2f)；"
                     "上坡方向 %+.0f°；上坡 %.2f m（⚠ 待俯視圖確認）",
                     float(self.params["leave_start_m"]), self.params["ramp_entry"], entry[0], entry[1],
                     float(self.params["ramp_heading_deg"]), float(self.params["climb_m"]))

    # ---------- 狀態 ----------
    def leave_start(self, ctx, attempt):
        """起點貼牆不能原地轉：先往前直走，走到離起點 leave_start_m。"""
        pose = ctx.pose()
        done = math.hypot(pose.x - ctx.home.x, pose.y - ctx.home.y) if pose else 0.0
        remaining = float(self.params["leave_start_m"]) - done
        if remaining <= 0.02:
            return StepResult.success(f"已離開起點 {done:.2f} m")
        return motion.drive_distance(ctx, remaining, float(self.params["speed_mps"]))

    def ramp_errors(self, ctx, pose):
        """目前 laser 相對「坡道中線」的誤差：(沿坡道前進了多少, 左右偏多少（左正）)。"""
        ex, ey = self.ramp_entry_map(ctx)
        return motion.line_errors(pose, ex, ey, self.ramp_heading(ctx))

    def go_to_ramp(self, ctx, attempt):
        """開到「轉向前的點」：原地轉是繞右側的轉軸，轉完 laser 會移位，
        所以先算好轉之前要停在哪裡，轉到上坡方向之後 laser 才會剛好落在 ramp_entry（坡道中線上）。"""
        ex, ey = self.ramp_entry_map(ctx)
        pose = ctx.pose()
        px, py = motion.point_before_turn(ctx, pose, ex, ey, self.ramp_heading(ctx))
        ctx.log.info("坡道對準點 (%.2f, %.2f)；考慮轉軸偏移，轉向前先開到 (%.2f, %.2f)", ex, ey, px, py)
        return motion.go_to_point(ctx, px, py, float(self.params["speed_mps"]), tol_m=0.06)

    def face_ramp(self, ctx, attempt):
        r = motion.turn_to_heading(ctx, self.ramp_heading(ctx))
        if not r.ok:
            return r
        along, lateral = self.ramp_errors(ctx, ctx.pose())
        ctx.log.info("對準坡道：沿坡道 %+.2f m、左右偏 %+.2f m（容許 ±%.2f）",
                     along, lateral, float(self.params["ramp_lateral_tol_m"]))
        r.data.update(along_m=along, lateral_m=lateral)
        return r

    def climb_speed(self, attempt):
        """第 attempt 次嘗試衝台階的速度（climb_speeds_mps 用完就一直用最後一個）。"""
        speeds = [float(v) for v in self.params["climb_speeds_mps"]]
        return speeds[min(attempt, len(speeds)) - 1]

    def climb(self, ctx, attempt):
        """沿上坡方向前進到 climb_m（以「對準點沿坡道方向的投影」計算剩下距離）。

        坡道起點有約 8 cm 的台階：
        - 每次嘗試用 climb_speeds_mps 裡越來越快的速度衝；第 2 次以後先倒車 climb_runup_m 助跑
        - 進度超過 climb_slow_after_m（後輪也過了台階）就降到 climb_cruise_mps
          （如果之前是在降速後卡住，表示斜坡也需要速度 → 之後不降速）
        - 停車後確認進度在 deck_progress_m 內（整台車在平台上），並用 LiDAR 命中率確認升高了
        """
        p = self.params
        pose = ctx.pose()
        h = self.ramp_heading(ctx)
        progress, lateral = self.ramp_errors(ctx, pose) if pose else (0.0, 0.0)
        tol = float(p["ramp_lateral_tol_m"])
        if abs(lateral) > tol:
            # 橋面寬約 0.68 m、車寬約 0.33 m：偏太多會從側邊掉下去 → 不上坡，結束任務（之後再加自動修正）
            return StepResult.failure(Fail.ERROR, f"沒對準坡道中線：左右偏 {lateral:+.2f} m（容許 ±{tol:.2f}）",
                                      lateral_m=lateral)
        climb_m = float(p["climb_m"])
        if climb_m - progress <= 0.03:
            return self.check_on_deck(ctx, f"已在橋上（沿坡道 {progress:.2f} m）")

        # 第 2 次以後：倒車助跑（後方是剛剛開過來的空地；有後方防撞監視）
        if attempt > 1:
            runup = float(p["climb_runup_m"])
            ctx.log.info("上坡第 %d 次：先倒車 %.2f m 助跑（目前沿坡道 %.2f m）", attempt, runup, progress)
            r = motion.drive_distance(ctx, -runup, 0.15)
            if not r.ok:
                ctx.log.warning("助跑倒車沒有走完：%s（照樣往前衝）", r.short())
            pose = ctx.pose()
            progress, lateral = self.ramp_errors(ctx, pose)

        heading_err = math.degrees(math.atan2(math.sin(ctx.heading - h), math.cos(ctx.heading - h)))
        if abs(heading_err) > 5:
            r = motion.turn_by(ctx, -heading_err)
            if not r.ok:
                return r

        fast = self.climb_speed(attempt)
        slow_after = float(p["climb_slow_after_m"])
        cruise = float(p["climb_cruise_mps"])
        if ctx.memory.get("climb_stuck_on_slope"):
            cruise = fast                   # 上次在斜坡（降速後）卡住 → 這次全程用快速
        cruise = min(cruise, fast)

        def speed_at(along):
            # 還沒過台階：快速衝；過了：降速
            return fast if along < slow_after else cruise

        # 沿坡道中線開（drive_line 邊走邊修左右偏差）。
        # 2026-12-04：對準時朝向差 3° 左右，用直走上坡一路往右偏到 −0.09 m（logs/20261204_181253_task2）。
        # 輪子撞台階那一段（climb_no_steer_m）不轉向，避免一邊撞一邊轉；過了台階再修。
        ex, ey = self.ramp_entry_map(ctx)
        no_steer = tuple(float(v) for v in p["climb_no_steer_m"])
        ctx.log.info("上坡第 %d 次：從沿坡道 %.2f m 走到 %.2f m；%.2f m/s 衝台階，進度 %.2f m 以後 %.2f m/s；"
                     "進度 %.2f~%.2f m 不轉向", attempt, progress, climb_m, fast, slow_after, cruise, *no_steer)
        r = motion.drive_line(ctx, ex, ey, h, climb_m, fast, speed_at=speed_at,
                              front_stop_m=float(p["climb_front_stop_m"]),
                              max_lateral_m=float(p["bridge_max_lateral_m"]), no_steer=no_steer)
        reached = r.data.get("along_m", progress)
        if not r.ok:
            if r.reason == Fail.STUCK and reached >= slow_after:
                ctx.memory["climb_stuck_on_slope"] = True
                ctx.log.warning("降速後在斜坡上卡住（進度 %.2f m）：下次全程用快速", reached)
            r.data.update(progress_m=reached, speed_mps=fast)
            return r
        return self.check_on_deck(ctx, f"上坡到 {reached:.2f} m（衝台階 {fast:.2f} m/s，左右偏 {r.data['lateral_m']:+.3f} m）")

    @staticmethod
    def hit_ratio(scan):
        """LiDAR 命中比例。平台上 LiDAR 高過外圍矮牆，命中率會從 ~0.97 掉到 ~0.07（2026-12-04 Unity 實測）。"""
        return sum(1 for h in scan.hits if h) / (len(scan.hits) or 1)

    def check_on_deck(self, ctx, detail):
        """確認整台車在平台上：
        1. 沿坡道進度在 deck_progress_m 範圍內（車頭、車尾都在平台上）
        2. LiDAR 升高了：命中率 ≤ deck_max_hit_ratio（在地面上幾乎每條都打得到牆）
        兩項都要成立，不然失敗（不重試，結束任務，避免在不確定的位置繼續開）。
        """
        ctx.sleep(0.5)                       # 等車身穩定
        scan = ctx.scan()
        pose = ctx.pose()
        progress, lateral = self.ramp_errors(ctx, pose)
        lo, hi = (float(v) for v in self.params["deck_progress_m"])
        ratio = self.hit_ratio(scan)
        max_ratio = float(self.params["deck_max_hit_ratio"])
        data = {"progress_m": progress, "lateral_m": lateral, "hit_ratio": ratio}
        ctx.log.info("平台檢查：沿坡道 %.2f m（平台範圍 %.2f ~ %.2f），左右偏 %+.2f m；"
                     "LiDAR 命中 %.0f%%（平台上應 ≤ %.0f%%）",
                     progress, lo, hi, lateral, ratio * 100, max_ratio * 100)
        if not lo - 0.02 <= progress <= hi + 0.02:
            return StepResult.failure(Fail.ERROR, f"停車位置不在平台上：沿坡道 {progress:.2f} m"
                                      f"（應在 {lo:.2f} ~ {hi:.2f}）", **data)
        if ratio > max_ratio:
            return StepResult.failure(Fail.ERROR, f"LiDAR 命中 {ratio:.0%}，看起來沒有升高（不在平台上？）", **data)
        return StepResult.success(detail, **data)

    # ---------- 過橋、下橋 ----------
    def door_wall(self, ctx, scan):
        """在橋上時 LiDAR 高過外圍矮牆，只剩右側（−x）門那面高牆看得到。
        回傳 (laser 到門牆的垂直距離, 牆在 laser 座標的方向角) 或 (None, None)。

        合理範圍過濾（2026-12-04：下橋時右側掃到別的東西，算出 −1.425 m 的假偏差）：
        - 直線度 ≥ 0.95、至少 4 點
        - 牆要跟車頭大致平行（|方向角| ≤ door_wall_max_angle_deg）
        - 由距離算出的 laser x 要在橋中線 ±door_wall_max_offset_m 內（橋寬 0.8，超過就不是門牆）
        """
        dist, ang, lin, n = wall_distance(scan, -90.0, 20.0, 4.0)
        if dist is None or lin < 0.95 or n < 4:
            return None, None
        if abs(math.degrees(ang)) > float(self.params["door_wall_max_angle_deg"]):
            return None, None
        ex, _ = self.ramp_entry_map(ctx)
        if abs(float(self.params["door_wall_x"]) + dist - ex) > float(self.params["door_wall_max_offset_m"]):
            return None, None
        return dist, ang

    def lateral_from_door_wall(self, ctx, scan):
        """用門牆量左右偏差（只拿來跟 odom 對照，記在 log）。
        門牆沿地圖 y 方向、在 x = door_wall_x；上坡方向是 −y，右邊就是 −x。"""
        dist, _ = self.door_wall(ctx, scan)
        if dist is None:
            return None
        ex, _ = self.ramp_entry_map(ctx)
        # 上坡方向 −y 時，「左」= +x，所以左右偏 = laser x − 中線 x
        return float(self.params["door_wall_x"]) + dist - ex

    def correct_heading_from_door_wall(self, ctx):
        """用門牆的方向修正朝向估計（牆沿地圖 y 方向）。
        牆在 laser 座標的方向角 = (π/2 − 車頭朝向) 取 mod π → 車頭朝向 = π/2 − 角度（再取最接近目前估計的那個）。"""
        dist, ang = self.door_wall(ctx, ctx.scan())
        if ang is None:
            ctx.log.info("門牆看不清楚，不修正朝向")
            return
        cand = math.pi / 2 - ang
        diff = math.atan2(math.sin(cand - ctx.heading), math.cos(cand - ctx.heading))
        diff = (diff + math.pi / 2) % math.pi - math.pi / 2          # 牆線方向有 180° 的模糊
        if abs(math.degrees(diff)) > 8:
            ctx.log.warning("門牆算出的朝向跟估計差 %+.1f°，太大，不採用", math.degrees(diff))
            return
        ctx.log.info("用門牆修正朝向：%+.1f°（門牆距離 %.3f m）", math.degrees(diff), dist)
        ctx.heading += diff

    def cross_descend(self, ctx, attempt):
        """沿橋中線（對準點那條線）一路開到車尾離開另一端的坡道。

        - 左右偏差用 odom 修（drive_line）；門牆量到的偏差一起記在 log 對照
        - 偏差超過 bridge_max_lateral_m 立刻停（會掉下橋）
        - 每次重試速度加快（descend_speeds_mps），從目前位置接著走
        - 停車後確認：LiDAR 命中率恢復（回到地面）、正前方距離 ≈ 預期（用下牆確認位置）
        """
        p = self.params
        speeds = [float(v) for v in p["descend_speeds_mps"]]
        speed = speeds[min(attempt, len(speeds)) - 1]
        ex, ey = self.ramp_entry_map(ctx)
        h = self.ramp_heading(ctx)
        end = float(p["descend_end_m"])
        if attempt == 1:
            self.correct_heading_from_door_wall(ctx)
        along, lateral = self.ramp_errors(ctx, ctx.pose())
        ctx.log.info("過橋下橋第 %d 次：沿坡道 %.2f → %.2f m，速度 %.2f m/s，目前左右偏 %+.3f m",
                     attempt, along, end, speed, lateral)
        r = motion.drive_line(ctx, ex, ey, h, end, speed,
                              front_stop_m=float(p.get("descend_front_stop_m", 0.10)),
                              max_lateral_m=float(p["bridge_max_lateral_m"]),
                              lateral_check=lambda scan: self.lateral_from_door_wall(ctx, scan))
        if not r.ok:
            return r
        return self.check_off_bridge(ctx, r.detail)

    def check_off_bridge(self, ctx, detail):
        """確認下橋了：LiDAR 命中率恢復（又看得到矮牆）；正前方距離跟預期比較（記錄位置誤差）。"""
        ctx.sleep(0.5)
        scan = ctx.scan()
        along, lateral = self.ramp_errors(ctx, ctx.pose())
        ratio = self.hit_ratio(scan)
        need = float(self.params["ground_min_hit_ratio"])
        front = scan.front_distance(3)
        expected = float(self.params["far_wall_along_m"]) - along
        data = {"along_m": along, "lateral_m": lateral, "hit_ratio": ratio,
                "front_m": front, "expected_front_m": expected}
        ctx.log.info("下橋檢查：沿坡道 %.2f m，左右偏 %+.3f m；LiDAR 命中 %.0f%%（地面應 ≥ %.0f%%）；"
                     "正前方 %.2f m（預期 %.2f，差 %+.2f）",
                     along, lateral, ratio * 100, need * 100, front, expected, front - expected)
        if ratio < need:
            return StepResult.failure(Fail.ERROR, f"LiDAR 命中 {ratio:.0%}，看起來還在橋上", **data)
        if not math.isfinite(front) or abs(front - expected) > 0.15:
            ctx.log.warning("正前方距離跟預期差很多：odom 位置可能有誤差（先不中止）")
        return StepResult.success(detail, **data)

    # ---------- 迴轉（下橋後 → 通道起點）----------
    # 南邊空地只有約 1 m 深（橋尾 y −1.01 到下牆 y −2），轉軸在右邊 0.32 m，原地轉 180° 會掃到牆或橋尾。
    # 所以分兩次：原地左轉 90°（朝 +x）→ 往 +x 開 → 弧線左轉 90°（朝 +y），弧線結束剛好在通道中線上。
    # 幾何推算見 config/tasks.yaml 的 u_turn 說明。
    def heading_sf(self, ctx, deg):
        """「起點座標系」的角度（0 = 出發時車頭方向，左正）→ 地圖朝向。"""
        return ctx.home_heading + math.radians(float(deg))

    def bridge_box(self):
        """橋（含兩端坡道）的俯視範圍：LiDAR 看不到橋尾的矮坡道，轉向淨空要另外加進去。"""
        return [list(self.cfg["field_task2_3"]["bridge"])]

    def front_median(self, ctx, n=3, half_deg=3):
        """正前方距離（連取 n 次取中位數，避免單次雜訊）。"""
        vals = sorted(ctx.scan().front_distance(half_deg) for _ in range(n))
        return vals[n // 2]

    def stop_at_front(self, ctx, line, target, tol, speed, stop, name, lateral_source=None):
        """沿直線 line = (x0, y0, heading) 往前開，用「正前方 LiDAR」閉迴路停在離前方牆 target。

        1. 用目前正前方距離換算還要走多少，drive_line 開過去（同時修左右偏差）
        2. 再用正前方距離細修（drive_distance 前進 / 倒車），直到誤差 ≤ 1 cm（最多 3 次）
        3. 還差超過 tol → 失敗（ERROR）
        前方是矮牆（夾爪會伸到牆上方）→ 防撞用前輪前緣（low_obstacle），stop = 前輪前緣再留多少。
        """
        x0, y0, h = line
        front = self.front_median(ctx)
        along, _ = motion.line_errors(ctx.pose(), x0, y0, h)
        goal = along + min(front - target, 3.5)
        ctx.log.info("%s：正前方 %.3f m，目標 %.3f m → 沿線 %.2f → %.2f m", name, front, target, along, goal)
        if goal - along > 0.02:
            r = motion.drive_line(ctx, x0, y0, h, goal, speed, low_obstacle=True, front_stop_m=stop,
                                  lateral_source=lateral_source)
            if not r.ok:
                return r
        for _ in range(3):
            front = self.front_median(ctx)
            err = front - target
            if abs(err) <= 0.01:
                break
            ctx.log.info("  細修：正前方 %.3f m（差 %+.3f）→ %s %.3f m", front, err, "前進" if err > 0 else "倒車", abs(err))
            motion.drive_distance(ctx, err, 0.05, low_obstacle=True, front_stop_m=stop)
        front = self.front_median(ctx)
        err = front - target
        ctx.log.info("%s：正前方 %.3f m（目標 %.3f，差 %+.3f）", name, front, target, err)
        if abs(err) > tol:
            return StepResult.failure(Fail.ERROR, f"{name}正前方 {front:.3f} m，跟目標差 {err:+.3f} m（容許 ±{tol:.2f}）",
                                      front_m=front)
        return StepResult.success(f"{name}：正前方 {front:.3f} m", front_m=front, front_err_m=err)

    def u_approach(self, ctx, attempt):
        """沿橋中線往前開，用正前方 LiDAR（下牆）閉迴路停在 u_turn_front_m。"""
        p = self.params
        ex, ey = self.ramp_entry_map(ctx)
        return self.stop_at_front(ctx, (ex, ey, self.ramp_heading(ctx)), float(p["u_turn_front_m"]),
                                  float(p["u_turn_front_tol_m"]), float(p["u_turn_speed_mps"]),
                                  float(p["u_turn_front_stop_m"]), "迴轉點")

    def u_turn_east(self, ctx, attempt):
        """原地左轉到 +x（起點座標 u_turn_east_deg）。不允許弧線（弧線會往前衝向下牆）。
        淨空檢查：加上橋的範圍（LiDAR 看不到橋尾坡道）；周圍只有下牆和橋尾，都是矮的
        → 車頭用前輪前緣（low=True），夾爪會伸到它們上方。"""
        target = self.heading_sf(ctx, self.params["u_turn_east_deg"])
        r = motion.turn_to_heading(ctx, target, allow_arc=False, boxes=self.bridge_box(), low=True)
        if r.ok:
            pose = ctx.pose()
            ctx.memory["u_east_line"] = (pose.x, pose.y)      # 往 +x 開的直線起點（重試時不變）
            ctx.log.info("轉向 +x 後 laser (%.3f, %.3f)", pose.x, pose.y)
        return r

    def lane_point(self, ctx):
        """通道中線上的一點（地圖座標）：起點座標 x = lane_x_sf 的那條線。"""
        return ctx.start_frame_to_map(float(self.params["lane_x_sf"]), 0.0)

    def u_east(self, ctx, attempt):
        """往 +x 開到弧線起點：弧線（laser 半徑 R）結束時 laser 會往前 R、往左 R，
        所以要停在「通道中線 − R」的位置。"""
        h = self.heading_sf(ctx, self.params["u_turn_east_deg"])
        x0, y0 = ctx.memory.get("u_east_line") or (ctx.pose().x, ctx.pose().y)
        lx, ly = self.lane_point(ctx)
        R = float(self.params["u_arc_laser_radius_m"])
        to_along = (lx - x0) * math.cos(h) + (ly - y0) * math.sin(h) - R
        ctx.log.info("往 +x 開到弧線起點：沿線 %.2f m（通道中線 − 弧線半徑 %.2f）", to_along, R)
        if to_along <= 0.02:
            return StepResult.success("已在弧線起點")
        return motion.drive_line(ctx, x0, y0, h, to_along, float(self.params["u_turn_speed_mps"]))

    def u_arc(self, ctx, attempt):
        """弧線左轉到通道方向（+y）。結束時記錄離通道中線多遠。"""
        lane_h = self.heading_sf(ctx, self.params["lane_heading_deg"])
        angle = math.degrees(math.atan2(math.sin(lane_h - ctx.heading), math.cos(lane_h - ctx.heading)))
        r = motion.arc_turn(ctx, angle, speed=float(self.params["u_arc_speed_mps"]),
                            laser_radius_m=float(self.params["u_arc_laser_radius_m"]))
        if not r.ok:
            return r
        lx, ly = self.lane_point(ctx)
        _along, lateral = motion.line_errors(ctx.pose(), lx, ly, lane_h)
        scan = ctx.scan()
        right = scan.sector_min(-95, -85)
        ctx.log.info("迴轉完成：離通道中線 %+.3f m（左正）；右側（下牆）%.3f m", lateral, right)
        r.data.update(lane_lateral_m=lateral, right_wall_m=right)
        return r

    # ---------- 沿通道回藍色區（lane → park）----------
    # 迴轉後 odom 位置會偏幾公分（遠端轉向是瞬移旋轉，odom 速度積分沒算到；2026-12-04 弧線後差 3.3 cm），
    # 所以通道裡左右偏差改用「右側下牆的垂直距離」量（牆是絕對參考），odom 只當備用。
    def right_wall(self, scan):
        """右側（−90°）牆線：回傳 (垂直距離, 牆在 laser 座標的方向角) 或 (None, None)。
        合理範圍：直線度 ≥ 0.95、≥ 5 點、牆跟車頭大致平行、距離在 lane_right_wall_m ± lane_wall_max_dev_m 內。"""
        p = self.params
        dist, ang, lin, n = wall_distance(scan, -90.0, 25.0, 1.2)
        if dist is None or lin < 0.95 or n < 5 or abs(math.degrees(ang)) > 15:
            return None, None
        if abs(dist - float(p["lane_right_wall_m"])) > float(p["lane_wall_max_dev_m"]):
            return None, None
        return dist, ang

    def lane_lateral_from_wall(self, scan):
        """左右偏差（左正）= 右牆距離 − 目標距離（離右牆越遠 = 越偏左）。"""
        dist, _ = self.right_wall(scan)
        return None if dist is None else dist - float(self.params["lane_right_wall_m"])

    def lane_line(self, ctx):
        lx, ly = self.lane_point(ctx)
        return lx, ly, self.heading_sf(ctx, self.params["lane_heading_deg"])

    def correct_heading_from_right_wall(self, ctx, lane_h):
        """用右牆的方向修正朝向估計（右牆跟通道平行）。
        牆在 laser 座標的方向角 ang = 牆的地圖方向 − 車頭朝向（mod 180°）→ 朝向 = 通道方向 − ang。"""
        _dist, ang = self.right_wall(ctx.scan())
        if ang is None:
            ctx.log.info("右牆看不清楚，不修正朝向")
            return
        diff = wrap_rad((lane_h - ang) - ctx.heading)
        diff = (diff + math.pi / 2) % math.pi - math.pi / 2
        if abs(math.degrees(diff)) > 10:
            ctx.log.warning("右牆算出的朝向跟估計差 %+.1f°，太大，不採用", math.degrees(diff))
            return
        ctx.log.info("用右牆修正朝向：%+.1f°", math.degrees(diff))
        ctx.heading = wrap_rad(ctx.heading + diff)

    def lane(self, ctx, attempt):
        """沿下牆通道往 +y 開，停在正前方（右牆 y=2）park_slow_front_m 的地方。左右偏差用右牆量。"""
        p = self.params
        line = self.lane_line(ctx)
        if attempt == 1:
            self.correct_heading_from_right_wall(ctx, line[2])
        lat = self.lane_lateral_from_wall(ctx.scan())
        ctx.log.info("通道起點：右牆量到左右偏 %s", f"{lat:+.3f} m" if lat is not None else "（看不到右牆）")
        return self.stop_at_front(ctx, line, float(p["park_slow_front_m"]), 0.05, float(p["lane_speed_mps"]),
                                  float(p["park_front_stop_m"]), "通道終點", lateral_source=self.lane_lateral_from_wall)

    def park(self, ctx, attempt):
        """慢慢開進藍色區：正前方 LiDAR 閉迴路停在 park_front_m（前方是矮牆，用前輪前緣）。
        停好後檢查前後、左右、朝向；debug 真實位置算車身離藍色區四邊多遠（只記 log，給報告用）。"""
        p = self.params
        line = self.lane_line(ctx)
        r = self.stop_at_front(ctx, line, float(p["park_front_m"]), float(p["park_front_tol_m"]),
                               float(p["park_speed_mps"]), float(p["park_front_stop_m"]), "停車",
                               lateral_source=self.lane_lateral_from_wall)
        if not r.ok:
            return r
        ctx.sleep(0.3)
        scan = ctx.scan()
        dist, ang = self.right_wall(scan)
        lateral = None if dist is None else dist - float(p["lane_right_wall_m"])
        tilt = None if ang is None else math.degrees(ang)
        front = self.front_median(ctx)
        ctx.log.info("停車結果：正前方 %.3f m（目標 %.3f）；右牆 %s（目標 %.3f）；車頭跟牆歪 %s",
                     front, float(p["park_front_m"]), f"{dist:.3f} m" if dist is not None else "?",
                     float(p["lane_right_wall_m"]), f"{tilt:+.1f}°" if tilt is not None else "?")
        self.log_zone_margins(ctx, scan)
        data = {"front_m": front, "lateral_m": lateral, "tilt_deg": tilt}
        tol = float(p["park_lateral_tol_m"])
        if lateral is not None and abs(lateral) > tol:
            return StepResult.failure(Fail.ERROR, f"停車左右偏 {lateral:+.3f} m（容許 ±{tol:.2f}）", **data)
        return StepResult.success(f"停進藍色區：正前方 {front:.3f} m、左右偏 "
                                  f"{lateral:+.3f} m" if lateral is not None else "停進藍色區（右牆看不到）", **data)

    def log_zone_margins(self, ctx, scan):
        """（只供 debug / 報告）用 debug 真實位置算車身俯視外形離藍色區四邊多遠。不拿來控制。"""
        truth = getattr(scan, "debug_true_pose", None)
        zone = self.cfg.get("field_task2_3", {}).get("blue_zone")
        outline = ctx.geo.get("visual_outline_m")
        if truth is None or not zone or not outline:
            return
        f, b, l, r = (float(v) for v in outline)
        c, s_ = math.cos(truth.yaw), math.sin(truth.yaw)
        pts = [(truth.x + dx * c - dy * s_, truth.y + dx * s_ + dy * c) for dx in (f, -b) for dy in (l, -r)]
        xs, ys = [q[0] for q in pts], [q[1] for q in pts]
        x0, x1, y0, y1 = (float(v) for v in zone)
        m = {"x0": min(xs) - x0, "x1": x1 - max(xs), "y0": min(ys) - y0, "y1": y1 - max(ys)}
        inside = all(v >= 0 for v in m.values())
        ctx.log.info("[debug 真實位置，只供分析] 車身離藍色區邊緣：x−%.3f x+%.3f y−%.3f y+%.3f m → %s",
                     m["x0"], m["x1"], m["y0"], m["y1"], "整台在藍色區內" if inside else "⚠ 有部分在藍色區外")
