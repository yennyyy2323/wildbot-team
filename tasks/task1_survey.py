"""任務 1 巡視模式（第 1 步：只看、不抓）：不靠事先知道的場地圖，自己探索整個場地，記下所有熊貓。

流程：
    arm_up（手臂抬起、載入 YOLO）→ survey（巡視）→ return_start（開回起點附近）→ DONE

survey 怎麼做（core/explore_map.py 的格子地圖）：
  1. 在起點拍照（起點貼牆，只在 tight_sweep_deg 範圍內轉，跟任務 1 原本的掃描一樣不會擦牆）
  2. 每拍一張：相機視野內看得到的空地標成「已巡視」；看到熊貓就換算地圖位置記進清單（同一隻合併）
  3. 選下一個巡視點：開得到（離障礙物 ≥ spin_clear_m，原地轉一圈也不會撞）、
     「能新看到的還沒巡視空地」最多、路又不遠 → 分數 = 新看到面積 − path_cost × 路徑長
  4. 用 Dijkstra 在障礙物地圖上找路、簡化成幾段直線，每段：繞 laser 原地轉 → 直行（LiDAR 防撞）→
     停下來用 LiDAR 對齊地圖修正位置 → 重新規劃（每段都重算，走錯一點也會修回來）
  5. 到了巡視點：只轉向「還有沒看過的空地」的方向拍照（不一定轉一整圈）
  6. 沒有巡視點能再多看到 min_gain_m2 以上、或時間到 → 結束；印出熊貓清單、存地圖

LiDAR 看不到的東西：熊貓（太矮）規劃時當障礙物（panda_radius_m）；設定檔的禁止區（keepout_field_boxes，
例如橋）也是。實體比賽場地不同，可以把 keepout_field_boxes 改成 []。
debug_true_pose（Unity 真實位置）只拿來畫對照線、算誤差寫進 log，不用來控制。

輸出（logs/<時間>_task1/）：survey_map.png（最後的地圖）、survey/map_XX.png（每個巡視點）、
survey.json（熊貓清單、巡視點、覆蓋率）、detect/（每張照片的 YOLO 框）。
參數：config/tasks.yaml 的 tasks.task1.survey。
"""

from __future__ import annotations

import json
import math
import time

from core import motion
from core.explore_map import ExploreMap
from core.result import Fail, StepResult
from core.task_base import DONE, State
from robot import Pose2D, wrap_rad

from .task1_panda import Task1Panda, det_color


def _ang(a):
    """角度（°）換到 (−180, 180]。"""
    return math.degrees(wrap_rad(math.radians(a)))


class Task1Survey(Task1Panda):
    name = "task1"           # 共用 tasks.task1 的相機模型、YOLO 參數；巡視參數在 tasks.task1.survey

    def build_states(self):
        return [
            State("arm_up", self.arm_up, next="survey"),
            State("survey", self.survey, next="return_start"),
            State("return_start", self.return_start, next=DONE),
        ]

    # ---------- 準備 ----------
    def on_start(self, ctx):
        super().on_start(ctx)                     # 手臂抬起（背景）+ 載入 YOLO
        sp = self.sp = self.params["survey"]
        home = ctx.home
        if home is None:
            raise RuntimeError("巡視模式需要 odom 位置（實機沒有 odom，還不能用）")
        self.map = ExploreMap((home.x, home.y), float(sp["map_size_m"]), float(sp["cell_m"]))
        field = self.cfg.get(sp.get("field", "field_task2_3"), {})
        view_block = set(sp.get("keepout_blocks_view") or [])
        for name in sp.get("keepout_field_boxes") or []:
            box = field.get(name) or (field.get("obstacles") or {}).get(name)
            if box:
                self.map.add_keepout_box(*(float(v) for v in box), blocks_view=name in view_block)
                ctx.log.info("禁止區（設定檔 %s）：%s%s", name, box, "，擋相機視線" if name in view_block else "")
        self.off = [0.0, 0.0]                     # LiDAR 對齊地圖累積的位置修正（加在 odom 上）
        self.trail, self.true_trail, self.viewpoints = [], [], []
        self.failed_goals = []
        self.photos = 0
        self.vp_now = 0
        ctx.memory["targets"] = []
        (ctx.robot.run_dir / "survey").mkdir(parents=True, exist_ok=True)

    # ---------- 位姿（odom + 地圖對齊的修正）----------
    def pose(self, ctx, fresh=True):
        p = ctx.pose() if fresh else Pose2D(*ctx.odom_xy(), ctx.heading)
        return Pose2D(p.x + self.off[0], p.y + self.off[1], ctx.heading)

    def panda_position(self, ctx, det):
        """框 → 熊貓地圖位置（用修正過的位姿；覆寫 Task1Panda 的版本）。"""
        dist = self.distance_m(det)
        if dist is None:
            return None
        pose = self.pose(ctx)
        h = pose.yaw + math.radians(self.bearing_deg(det))
        return pose.x + dist * math.cos(h), pose.y + dist * math.sin(h)

    def observe(self, ctx, match=True):
        """停著取一次 LiDAR：先對齊地圖修正位姿，再畫進地圖。回傳修正後的位姿。"""
        sp = self.sp
        ctx.sleep(float(sp.get("settle_s", 0.2)))
        scan = ctx.scan()
        p = self.pose(ctx, fresh=False)
        if match:
            m = self.map.match_scan(p.x, p.y, p.yaw, scan, float(sp["match_xy_m"]), float(sp["match_step_m"]),
                                    float(sp["match_yaw_deg"]))
            if m is not None:
                dx, dy, dyaw, before, after = m
                if after > float(sp["match_accept_m"]):
                    # 對不上（可能撞到東西被推歪、或看到地圖上還沒有的東西）：不修正、也不畫進地圖，免得把地圖弄髒
                    ctx.log.warning("  LiDAR 對不上地圖（貼合 %.3f → %.3f m > %.3f）→ 這次不修正、不畫進地圖",
                                    before, after, float(sp["match_accept_m"]))
                    self.trail.append((p.x, p.y))
                    return p
                if after < before - 0.002 and (abs(dx) + abs(dy) > 1e-6 or abs(dyaw) > 1e-6):
                    self.off[0] += dx
                    self.off[1] += dy
                    ctx.heading = wrap_rad(ctx.heading + dyaw)
                    ctx.log.info("  LiDAR 對齊地圖：修正 (%+.3f, %+.3f) m、%+.1f°（貼合 %.3f → %.3f m）",
                                 dx, dy, math.degrees(dyaw), before, after)
                    p = self.pose(ctx, fresh=False)
        self.map.insert_scan(p.x, p.y, p.yaw, scan, float(sp["lidar_range_m"]))
        self.trail.append((p.x, p.y))
        t = scan.debug_true_pose                  # ⚠ 只用來畫對照線、算誤差（不用來控制）
        if t is not None:
            self.true_trail.append((t.x, t.y))
            ctx.log.info("  位姿估計 (%.2f, %.2f) %.0f°；[debug] 真實 (%.2f, %.2f) %.0f°，誤差 %.3f m、%+.1f°",
                         p.x, p.y, math.degrees(p.yaw), t.x, t.y, math.degrees(t.yaw),
                         math.hypot(p.x - t.x, p.y - t.y), math.degrees(wrap_rad(p.yaw - t.yaw)))
        return p

    # ---------- 拍照 ----------
    def update_blocks(self):
        r = float(self.sp["panda_radius_m"])
        self.map.set_blocks([(t["pos"][0], t["pos"][1], r) for t in self.ctx.memory.get("targets", [])],
                            float(self.sp.get("panda_view_radius_m", 0.0)))

    def photo(self, ctx, vp):
        """拍一張：標記已巡視、記下熊貓。"""
        sp = self.sp
        pose = self.pose(ctx)
        name = f"survey_{vp:02d}_{self.photos:03d}"
        self.photos += 1
        dets = self.find_panda(ctx, name, far=True)
        found = 0
        for d in dets:
            dist = self.distance_m(d)
            if dist is None or dist > float(sp["detect_max_m"]):
                ctx.log.info("    （太遠 / 看不到腳，不記）%s", self.describe(d))
                continue
            pos = self.panda_position(ctx, d)
            self.add_target(ctx, pos, det_color(d))
            found += 1
            ctx.log.info("    熊貓：%s → 地圖 (%.2f, %.2f)", self.describe(d), pos[0], pos[1])
        if found:
            self.update_blocks()                    # 先更新熊貓（會擋視線），再標「看過」：熊貓後面的地板不算看過
        new = self.map.mark_seen(pose.x, pose.y, pose.yaw, float(sp["half_fov_deg"]),
                                 float(sp["view_min_m"]), float(sp["view_max_m"]))
        ctx.log.info("  拍照 %s：朝 %.0f°，新巡視 %.2f m²，看到熊貓 %d 隻", name, math.degrees(pose.yaw), new, found)

    def look_around(self, ctx, vp, tight):
        """在目前位置拍照：先拍正前方，再只轉向還有沒看過空地的方向。
        tight（貼牆、淨空不夠轉一圈）：只在 tight_sweep_deg（相對現在朝向，左正）範圍內轉。"""
        sp = self.sp
        step = float(sp["photo_step_deg"])
        h0 = self.pose(ctx).yaw
        rels = [_ang(k * step) for k in range(int(round(360 / step)))]
        if tight:
            lo, hi = (float(v) for v in sp["tight_sweep_deg"])
            rels = [r for r in rels if lo - 1e-6 <= r <= hi + 1e-6]
        self.photo(ctx, vp)
        done = {0.0}
        cur = 0.0
        for _ in range(len(rels)):
            p = self.pose(ctx)
            tg = self.map.targets()
            need = [r for r in rels if r not in done and
                    self.map.gain(p.x, p.y, float(sp["view_min_m"]), float(sp["view_max_m"]),
                                  h0 + math.radians(r), float(sp["half_fov_deg"]), tg) >= float(sp["min_photo_m2"])]
            if not need:
                break
            if tight:                               # 不繞過禁止的角度：直接往目標方向轉
                nxt = min(need, key=lambda r: abs(r - cur))
                turn = nxt - cur
            else:                                   # 選總轉角比較小的方向（往左一路轉 / 往右一路轉）
                left = [((r - cur) % 360, r) for r in need]
                right = [((cur - r) % 360, r) for r in need]
                if max(left)[0] <= max(right)[0]:
                    turn, nxt = min(left)
                else:
                    t, nxt = min(right)
                    turn = -t
            r = self.spin(ctx, turn, tag="survey")
            done.add(nxt)
            if not r.ok:
                ctx.log.warning("  轉向拍照卡住：%s → 不再轉", r.short())
                break
            self.observe(ctx)                       # 每轉一次就對齊地圖：連續轉很多次，朝向誤差才不會累積
            cur = _ang(math.degrees(wrap_rad(self.pose(ctx).yaw - h0)))
            self.photo(ctx, vp)

    # ---------- 選巡視點 / 開過去 ----------
    def passable(self, escape=True, here=None):
        """可以走的格子。escape：起點附近放寬淨空；here：車子現在的位置附近也放寬
        （開到邊緣、或新看到的障礙物 / 熊貓讓淨空變小時，車子才離得開）。
        淨空用 drive_clear(here)：平常 drive_clear_m；從這裡回不了起點時才放寬（drive_clear_fallback_m）。"""
        sp = self.sp
        clear = self.drive_clear(here) if here is not None else float(sp["drive_clear_m"])
        esc = []
        if escape:
            h = self.ctx.home
            esc.append((h.x, h.y, float(sp["escape_radius_m"]), float(sp["escape_clear_m"])))
        if here is not None:
            esc.append((here[0], here[1], float(sp["here_radius_m"]), float(sp["escape_clear_m"])))
        return self.map.passable(clear, esc or None)

    def drive_clear(self, here):
        """要離障礙物多遠才算可以走：先用 drive_clear_m，從 here 規劃不回起點就依序放寬 drive_clear_fallback_m。
        2026-12-07 Unity（logs/20261207_214459_survey）：車子開進西南邊之後才看到場地中間的熊貓，
        熊貓和骰子 A 之間只剩約 0.70 m（0.36 兩邊要 0.72）→ 回起點、去東北邊都找不到路，紫熊貓沒巡到、回不了家。
        用存下的 LiDAR 重建地圖：0.34 就有路（路上最小淨空 0.35）。"""
        sp = self.sp
        h = self.ctx.home
        hi, hj = self.map.cell(h.x, h.y)
        for k, c in enumerate([float(sp["drive_clear_m"])] + [float(v) for v in sp.get("drive_clear_fallback_m") or []]):
            esc = [(h.x, h.y, float(sp["escape_radius_m"]), float(sp["escape_clear_m"])),
                   (here[0], here[1], float(sp["here_radius_m"]), float(sp["escape_clear_m"]))]
            dist, _ = self.map.plan(here, self.map.passable(c, esc))
            if math.isfinite(dist[hi, hj]):
                if k > 0 and getattr(self, "_relaxed", None) != c:
                    self.ctx.log.warning("  淨空 %.2f m 回不了起點（通道被熊貓 / 障礙物擋窄）→ 放寬到 %.2f m", float(sp["drive_clear_m"]), c)
                self._relaxed = c if k > 0 else None
                return c
        return float(sp["drive_clear_m"])

    def choose_viewpoint(self, ctx, pose):
        """挑下一個巡視點 → (x, y, 新看到面積, 路徑長) 或 None（沒有值得去的地方了）。"""
        sp = self.sp
        dist, _parent = self.map.plan((pose.x, pose.y), self.passable(here=(pose.x, pose.y)))
        cl = self.map.clearance()
        tg = self.map.targets()
        stride = max(1, int(round(float(sp["candidate_step_m"]) / self.map.res)))
        best = None
        n_cand = 0
        for i in range(0, self.map.n, stride):
            for j in range(0, self.map.n, stride):
                d = dist[i, j]
                if not math.isfinite(d) or d < float(sp["min_move_m"]) or cl[i, j] < float(sp["spin_clear_m"]):
                    continue
                x, y = self.map.xy(i, j)
                if any(math.hypot(x - fx, y - fy) < 0.3 for fx, fy in self.failed_goals):
                    continue
                n_cand += 1
                g = self.map.gain(x, y, float(sp["view_min_m"]), float(sp["view_max_m"]), targets=tg)
                if g < float(sp["min_gain_m2"]):
                    continue
                score = g - float(sp["path_cost_m2_per_m"]) * d
                if best is None or score > best[0]:
                    best = (score, x, y, g, d)
        seen, total = self.map.coverage()
        ctx.log.info("選巡視點：候選 %d 個；已巡視 %.1f / %.1f m²（%.0f%%）", n_cand, seen, total,
                     100 * seen / max(total, 1e-6))
        if best is None:
            return None
        return best[1:]

    def go_to(self, ctx, goal, escape=True, tol=None, look=True):
        """開到 goal（地圖座標）：每段都重新規劃 → 繞 laser 轉向下一個轉折點 → 直行 → LiDAR 對齊地圖。"""
        sp = self.sp
        tol = float(tol or sp["goal_tol_m"])
        fails = 0
        for leg in range(int(sp["max_legs"])):
            ctx.check()
            pose = self.pose(ctx)
            gap = math.hypot(goal[0] - pose.x, goal[1] - pose.y)
            if gap <= tol:
                return True
            pas = self.passable(escape, here=(pose.x, pose.y))
            _dist, parent = self.map.plan((pose.x, pose.y), pas)
            gi = self.map.cell(*goal)
            cells = self.map.path_cells(parent, gi)
            if len(cells) < 2:
                ctx.log.warning("  到 (%.2f, %.2f) 找不到路", goal[0], goal[1])
                return False
            pts = self.map.simplify(cells, pas, float(sp["max_leg_m"]))
            wx, wy = pts[1] if len(pts) > 1 else goal
            if len(pts) == 2:
                wx, wy = goal                       # 最後一段直接對準目標（不是格子中心）
            want = math.atan2(wy - pose.y, wx - pose.x)
            turn = math.degrees(wrap_rad(want - pose.yaw))
            ctx.log.info("  第 %d 段：往 (%.2f, %.2f)，距離 %.2f m，轉 %+.0f°（路線 %d 個轉折點）", leg + 1, wx, wy,
                         math.hypot(wx - pose.x, wy - pose.y), turn, len(pts) - 1)
            if abs(turn) > float(sp["turn_tol_deg"]):
                r = self.spin(ctx, turn, tag="survey")
                if not r.ok:
                    ctx.log.warning("  轉向卡住：%s", r.short())
                    self.observe(ctx)
                    fails += 1
                    if fails > 2:
                        return False
                    continue
                pose = self.pose(ctx)
            if look:
                # 出發前先用相機看前方：熊貓太矮 LiDAR 看不到，有新熊貓擋在路上就重新規劃（不會直接撞上去）
                n_before = len(ctx.memory.get("targets", []))
                self.photo(ctx, self.vp_now)
                if len(ctx.memory.get("targets", [])) > n_before and not self.map.line_ok(
                        (pose.x, pose.y), (wx, wy), self.passable(escape, here=(pose.x, pose.y))):
                    ctx.log.info("  前方有新看到的熊貓擋住 → 重新規劃")
                    continue
            run = math.hypot(wx - pose.x, wy - pose.y)
            r = motion.drive_distance(ctx, run, float(sp["speed_mps"]))
            if not r.ok:
                ctx.log.warning("  直行被擋：%s → 退 %.2f m、重新規劃", r.short(), float(sp["back_m"]))
                motion.drive_distance(ctx, -float(sp["back_m"]), 0.1)
                fails += 1
            self.observe(ctx)
            if fails > 2:
                return False
        pose = self.pose(ctx)
        return math.hypot(goal[0] - pose.x, goal[1] - pose.y) <= tol * 2

    def tight_here(self, ctx):
        """現在的位置淨空不夠原地轉一圈（例如起點貼牆）？"""
        pose = self.pose(ctx)
        i, j = self.map.cell(pose.x, pose.y)
        return float(self.map.clearance()[i, j]) < float(self.sp["spin_clear_m"])

    # ---------- 輸出 ----------
    def panda_list(self):
        out = []
        for t in self.ctx.memory.get("targets", []):
            out.append((t["pos"][0], t["pos"][1], self.target_color(t), t["n"]))
        return out

    def save_map(self, ctx, name, title=""):
        import cv2
        pose = self.pose(ctx, fresh=False)
        img = self.map.render(trail=self.trail, true_trail=self.true_trail, viewpoints=self.viewpoints,
                              pandas=self.panda_list(), robot=(pose.x, pose.y, pose.yaw), title=title)
        path = ctx.robot.run_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), img)
        return path

    # ---------- 狀態 ----------
    def survey(self, ctx, attempt):
        sp = self.sp
        t0 = time.monotonic()
        pose = self.observe(ctx, match=False)
        self.viewpoints.append((pose.x, pose.y))
        tight = self.tight_here(ctx)
        ctx.log.info("★ 巡視點 0（起點）：(%.2f, %.2f)%s", pose.x, pose.y, "，貼牆只轉一部分" if tight else "")
        self.look_around(ctx, 0, tight)
        self.save_map(ctx, "survey/map_00.png", "viewpoint 0")
        reason = "到達巡視點上限"
        for vp in range(1, int(sp["max_viewpoints"]) + 1):
            if time.monotonic() - t0 > float(sp["max_time_s"]):
                reason = "巡視時間用完"
                break
            pose = self.observe(ctx)
            goal = self.choose_viewpoint(ctx, pose)
            if goal is None:
                reason = f"沒有巡視點能再多看到 {float(sp['min_gain_m2']):.2f} m² 以上"
                break
            x, y, g, d = goal
            ctx.log.info("★ 巡視點 %d：(%.2f, %.2f)，預計新看到 %.2f m²，路徑 %.2f m", vp, x, y, g, d)
            self.vp_now = vp
            if not self.go_to(ctx, (x, y)):
                ctx.log.warning("  到不了巡視點 %d，換別的", vp)
                self.failed_goals.append((x, y))
                continue
            pose = self.pose(ctx)
            self.viewpoints.append((pose.x, pose.y))
            self.look_around(ctx, vp, self.tight_here(ctx))
            self.save_map(ctx, f"survey/map_{vp:02d}.png", f"viewpoint {vp}")
        seen, total = self.map.coverage()
        pandas = self.panda_list()
        ctx.log.info("★ 巡視結束（%s）：%d 個巡視點、拍 %d 張、已巡視 %.1f / %.1f m²（%.0f%%）、%.0f 秒",
                     reason, len(self.viewpoints), self.photos, seen, total, 100 * seen / max(total, 1e-6),
                     time.monotonic() - t0)
        ctx.log.info("★ 熊貓清單（%d 隻）：", len(pandas))
        for k, (x, y, color, n) in enumerate(pandas):
            ctx.log.info("   %d. 地圖 (%.2f, %.2f)，%s，看到 %d 次", k + 1, x, y, color or "顏色不明", n)
        ctx.memory["survey"] = {"reason": reason, "viewpoints": self.viewpoints, "photos": self.photos,
                                "seen_m2": round(seen, 2), "free_m2": round(total, 2),
                                "pandas": [{"x": round(x, 3), "y": round(y, 3), "color": c, "seen": n}
                                           for x, y, c, n in pandas],
                                "elapsed_s": round(time.monotonic() - t0, 1)}
        self.save_map(ctx, "survey_map.png", f"survey: {len(pandas)} pandas, {100 * seen / max(total, 1e-6):.0f}%")
        return StepResult.success(f"巡視完畢：{len(pandas)} 隻熊貓、已巡視 {100 * seen / max(total, 1e-6):.0f}%",
                                  pandas=len(pandas), coverage=seen / max(total, 1e-6))

    def return_start(self, ctx, attempt):
        """開回起點附近（測試找路；第 2 步會改成「照清單去抓」）。"""
        h = ctx.home
        ctx.log.info("開回起點 (%.2f, %.2f)", h.x, h.y)
        ok = self.go_to(ctx, (h.x, h.y), escape=True, tol=float(self.sp["home_tol_m"]))
        pose = self.pose(ctx)
        self.save_map(ctx, "survey_map_end.png", "back to start")
        err = math.hypot(pose.x - h.x, pose.y - h.y)
        if not ok:
            return StepResult.failure(Fail.STUCK, f"回不到起點（差 {err:.2f} m）", error_m=err)
        return StepResult.success(f"回到起點附近（差 {err:.2f} m）", error_m=err)

    def on_finish(self, ctx, report):
        report["survey"] = ctx.memory.get("survey")
        if ctx.memory.get("survey"):
            path = ctx.robot.run_dir / "survey.json"
            path.write_text(json.dumps(ctx.memory["survey"], ensure_ascii=False, indent=2), encoding="utf-8")
