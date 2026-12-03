"""TaskContext：任務執行時共用的東西（robot、設定、log、超時、位姿估計、journal）。

位姿估計（不使用 debug 真實位置）：
- 位置：odom 的位置（模擬器是實際物理速度積分，可信）。實機沒有 odom → None。
- 朝向：ctx.heading = 起點朝向 + 每次閉迴路轉向「LiDAR 量到的角度」累加。
  不用 odom 的 yaw（它是指令累加，被擋住時會錯，見 CLAUDE.md）。
"""

from __future__ import annotations

import math
import time

from robot import Pose2D, wrap_rad

from .result import StepTimeout, TaskAborted


class TaskContext:
    def __init__(self, robot, cfg, task_name):
        self.robot = robot
        self.cfg = cfg                       # load_task_config() 合併後的完整設定
        self.log = robot.log
        self.task_name = task_name
        self.mon = cfg["monitors"]
        self.geo = cfg["geometry"]
        self.journal = []                    # 每次嘗試 / 恢復 → task_report.json
        self.memory = {}                     # 任務自己存的東西（例如 detector、realign_ref）
        self.checkpoints = {}                # 計分點 → 時間
        self.home = None                     # 起點 odom 位姿（laser 位置）
        self.heading = 0.0                   # 目前朝向估計（rad，地圖座標）
        self.home_heading = 0.0
        self._deadline = None
        self._task_deadline = None
        self.last_scan = None

    # ---------- 時間 ----------
    def start_task_timer(self, seconds):
        self._task_deadline = time.monotonic() + seconds

    def start_deadline(self, seconds):
        self._deadline = time.monotonic() + seconds if seconds else None

    def clear_deadline(self):
        self._deadline = None

    def time_left(self):
        return None if self._deadline is None else self._deadline - time.monotonic()

    def check(self):
        """每個控制迴圈都要呼叫：超時就丟例外（run_step 會接住並停車）。"""
        now = time.monotonic()
        if self._task_deadline is not None and now > self._task_deadline:
            raise TaskAborted("整個任務超時")
        if self._deadline is not None and now > self._deadline:
            raise StepTimeout("這一步超時")

    def sleep(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.check()
            time.sleep(min(0.05, max(0.0, end - time.monotonic())))

    @property
    def dt(self):
        return 1.0 / float(self.mon.get("loop_hz", 10))

    # ---------- 感測 ----------
    def scan(self):
        """取一次 LiDAR（不在終端機洗版）。"""
        self.last_scan = self.robot.get_lidar(quiet=True)
        return self.last_scan

    def image(self):
        """取一張影像（BGR numpy）。"""
        return self.robot.get_image_array(quiet=True)

    def odom_xy(self, scan=None):
        scan = scan or self.last_scan
        if scan is None or scan.odom is None:
            return None
        return scan.odom.x, scan.odom.y

    # ---------- 位姿 ----------
    def wait_until_settled(self):
        """等車子「完全停好」：LiDAR 有足夠命中，而且連續 settle_window_sec 秒都沒在動。

        為什麼要等：按 Play 時車子從場外移到起點；LiDAR 剛連上的前幾筆可能 0 命中
        （實測 logs/20261203_200355_task2：第 1~3 筆命中 0）。在這之前記住起點會記錯。
        判斷「沒在動」：odom 位置變化 < settle_tol_m；沒有 odom（實機）就看 LiDAR 距離中位數變化。
        超過 settle_timeout_sec 還不穩定：用最後一筆並警告（不中止）。
        """
        m = self.mon
        timeout = float(m.get("settle_timeout_sec", 10))
        window = float(m.get("settle_window_sec", 0.6))
        tol = float(m.get("settle_tol_m", 0.005))
        min_hits = float(m.get("settle_min_hit_ratio", 0.5))
        t0 = time.monotonic()
        ref, ref_t = None, None
        while True:
            scan = self.scan()
            n = len(scan.hits) or 1
            hit_ratio = sum(1 for h in scan.hits if h) / n
            now = time.monotonic()
            if hit_ratio < min_hits:
                ref = None                                   # LiDAR 還沒準備好，重新計時
            elif ref is None:
                ref, ref_t = scan, now
            else:
                if scan.odom is not None and ref.odom is not None:
                    moved = math.hypot(scan.odom.x - ref.odom.x, scan.odom.y - ref.odom.y)
                else:                                        # 實機：比對每條射線的距離變化（中位數）
                    diffs = sorted(abs(a - b) for a, b, ha, hb in zip(scan.ranges, ref.ranges, scan.hits, ref.hits)
                                   if ha and hb)
                    moved = diffs[len(diffs) // 2] if diffs else math.inf
                if moved > tol:
                    ref, ref_t = scan, now                   # 還在動，從這筆重新計時
                elif now - ref_t >= window:
                    self.log.info("車子已停穩（等了 %.1f 秒，LiDAR 命中 %.0f%%）", now - t0, hit_ratio * 100)
                    return scan
            if now - t0 > timeout:
                self.log.warning("等了 %.0f 秒車子仍未停穩（LiDAR 命中 %.0f%%），用目前這筆當起點",
                                 timeout, hit_ratio * 100)
                return scan
            self.sleep(0.1)

    def remember_home(self):
        scan = self.wait_until_settled()
        self.home = scan.odom
        self.heading = self.home_heading = scan.odom.yaw if scan.odom else 0.0
        self.memory["home_scan"] = scan
        self.log.info("記住起點：%s（朝向 %.1f°）", self.home, math.degrees(self.heading))

    def add_turn(self, measured_rad):
        """閉迴路轉向完成後，把 LiDAR 量到的轉角加進朝向估計。"""
        self.heading = wrap_rad(self.heading + measured_rad)

    def pose(self):
        """目前位姿估計：位置用 odom，朝向用 ctx.heading。"""
        xy = self.odom_xy(self.scan())
        if xy is None:
            return None
        return Pose2D(xy[0], xy[1], self.heading)

    def start_frame_to_map(self, x, y):
        """「起點座標系」（x = 出發時車頭方向、y = 左方）→ 地圖座標。"""
        h = self.home
        c, s = math.cos(self.home_heading), math.sin(self.home_heading)
        return h.x + c * x - s * y, h.y + s * x + c * y

    # ---------- 紀錄 ----------
    def record(self, kind, name, result, **extra):
        entry = {"t": round(time.time(), 3), "kind": kind, "name": name, **result.to_dict(), **extra}
        self.journal.append(entry)
        return entry

    def checkpoint(self, name):
        self.checkpoints[name] = time.time()
        self.log.info("★ 計分點：%s", name)
