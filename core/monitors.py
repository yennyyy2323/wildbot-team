"""失敗判斷：卡住、撞到、轉向卡住、夾空。門檻都在 sim.yaml / real.yaml 的 monitors 區段。

這些類別只「判斷」，不控制車子；控制迴圈（motion.py）每一輪呼叫 update()/check()。
"""

from __future__ import annotations

import math
import time
from collections import deque

from .result import Fail, StepResult


class StuckDetector:
    """有送線速度，但一段時間內位置幾乎沒變 → 卡住。

    位置來源：odom（模擬器，實際速度積分）；沒有 odom（實機）→ 用 LiDAR 前 / 後距離的變化。
    """

    def __init__(self, mon):
        self.window = float(mon["stuck_window_sec"])
        self.min_move = float(mon["stuck_min_move_m"])
        self.min_cmd = float(mon["stuck_min_cmd_mps"])
        self.reset()

    def reset(self):
        self.history = deque()          # (時間, 位置量測)

    def update(self, cmd_linear, scan):
        now = time.monotonic()
        if abs(cmd_linear) < self.min_cmd:
            self.reset()
            return False
        if scan.odom is not None:
            value = (scan.odom.x, scan.odom.y)
        else:                            # 實機：用行進方向的距離
            value = scan.front_distance(15) if cmd_linear > 0 else scan.sector_min(165, 195)
        self.history.append((now, value))
        while self.history and now - self.history[0][0] > self.window:
            oldest = self.history.popleft()
        if not self.history or now - self.history[0][0] < self.window * 0.8:
            return False
        first = self.history[0][1]
        if isinstance(value, tuple):
            moved = math.hypot(value[0] - first[0], value[1] - first[1])
        else:
            moved = abs(value - first) if math.isfinite(value) and math.isfinite(first) else math.inf
        return moved < self.min_move


class CollisionGuard:
    """行進方向扇形最近距離太近 → 撞到（或快撞到）。

    距離是從 laser 量的，但車身會凸出去（夾爪在 laser 前方約 0.34 m），
    所以門檻 = 車身在那個方向的延伸（geometry.footprint_m）+ 安全距離（monitors.front_stop_m / rear_stop_m）。
    前方延伸預設用最凸出的夾爪（LiDAR 分不出障礙物高低，保守）；low=True 才用前輪前緣。
    """

    def __init__(self, mon, front_stop_m=None, geo=None, low=False, rear_stop_m=None):
        # low=True：前方確定是矮牆（例如停進藍色區）→ 車頭用低處前緣（前輪），不用夾爪
        front_ext = back_ext = 0.0
        if geo and "footprint_m" in geo:
            from .perception import front_extent
            front_ext, back_ext = front_extent(geo, low), float(geo["footprint_m"][1])
        self.front = front_ext + float(front_stop_m if front_stop_m is not None else mon["front_stop_m"])
        self.rear = back_ext + float(rear_stop_m if rear_stop_m is not None else mon["rear_stop_m"])
        self.half = float(mon["guard_sector_deg"])

    def check(self, scan, direction):
        """direction：+1 前進、-1 倒車、0 不動。危險就回傳失敗結果，否則 None。"""
        if direction > 0:
            d = scan.sector_min(-self.half, self.half)
            if d < self.front:
                return StepResult.failure(Fail.COLLISION, f"前方 {d:.2f} m < {self.front} m", distance_m=d)
        elif direction < 0:
            d = scan.sector_min(180 - self.half, 180 + self.half)
            if d < self.rear:
                return StepResult.failure(Fail.COLLISION, f"後方 {d:.2f} m < {self.rear} m", distance_m=d)
        return None


class TurnStallDetector:
    """轉向時，LiDAR 量到的累計轉角一段時間內幾乎沒增加 → 卡住（odom yaw 不能用，它是指令累加）。"""

    def __init__(self, mon):
        self.window = float(mon["turn_stall_window_sec"])
        self.min_deg = float(mon["turn_stall_min_deg"])
        self.reset()

    def reset(self):
        self.history = deque()

    def update(self, measured_rad):
        now = time.monotonic()
        self.history.append((now, measured_rad))
        while self.history and now - self.history[0][0] > self.window:
            self.history.popleft()
        if now - self.history[0][0] < self.window * 0.8:
            return False
        return abs(math.degrees(measured_rad - self.history[0][1])) < self.min_deg


class GraspChecker:
    """闔夾爪後：實際角度跟「完全闔起」差不到 grasp_empty_tol_deg → 夾空。"""

    def __init__(self, mon):
        self.close_deg = float(mon["grasp_close_deg"])
        self.tol = float(mon["grasp_empty_tol_deg"])

    def check(self, arm_result):
        after = arm_result.after
        if not after:
            return StepResult.success("沒有夾爪實際角度，無法判斷（需要相機確認）", unknown=True)
        gripper_after = after[2:] if len(after) == 4 else [after[2]]   # sim：兩爪；real：一個
        gap = min(abs(g - self.close_deg) for g in gripper_after)
        if gap < self.tol:
            return StepResult.failure(Fail.EMPTY_GRASP, f"夾爪闔到 {gripper_after}°，接近完全闔起 {self.close_deg}°",
                                      gripper_after=gripper_after)
        return StepResult.success(f"夾爪停在 {gripper_after}°（有夾到東西）", gripper_after=gripper_after)
