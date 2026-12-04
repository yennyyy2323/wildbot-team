"""離線假機器人：不開 Unity 就能測 core/ 的重試、恢復、閉迴路轉向。

模擬 Unity 實測到的行為（CLAUDE.md）：
- 原地轉繞「轉軸」轉，轉軸在 laser 右方 0.29 m。
- odom：位置 = 實際位移積分；yaw = 指令累加（被擋住也照加）。
- 車身（矩形）碰到牆就擋住，移動 / 轉動那一步不生效。
- 台階（steps）：前進時輪子越過台階線、但速度低於門檻 → 擋住（模擬坡道起點 8 cm 的台階，
  Unity 實測 0.12 m/s 卡住、0.5 m/s 爬得上去）。倒車越過不擋（下坡方向）。
- 升高區（high_zones）：laser 在這些矩形裡時，LiDAR 高過矮牆，只看得到 tall_walls 裡的牆
  （Unity 實測：平台上命中率從 ~97% 掉到 ~7%，只剩門那面高牆）。
- LiDAR：180 條、間隔 2°、左正（直接產生 robot.LidarScan）。
介面跟 robot.Robot 一樣（drive / stop / get_lidar / get_image_array / save_json / cfg / log / run_dir）。
"""

from __future__ import annotations

import json
import logging
import math
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from config_util import load_config
from robot import LidarScan, Pose2D, wrap_rad

def _rot(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s], [s, c]])


class FakeRobot:
    # 輪子在 laser 前後的位置（URDF 推算：前輪前緣 laser 前 0.11 m、後輪前緣 laser 後 0.18 m）
    WHEEL_POINTS = (0.11, -0.18)

    def __init__(self, walls=None, start=(1.0, 1.0, math.pi), rate_scale=1.0, speed_scale=1.0, steps=None,
                 high_zones=None, tall_walls=None, forbidden_boxes=None):
        # 牆：線段 [(x1, y1, x2, y2), ...]（地圖座標）；預設 4 m × 4 m 房間
        self.walls = np.array(walls or [(-2, -2, 2, -2), (2, -2, 2, 2), (2, 2, -2, 2), (-2, 2, -2, -2)], float)
        self.cfg = load_config("sim")
        geo = self.cfg["geometry"]
        # 車身與轉軸用 sim.yaml 的設定（跟 core 的淨空檢查一致）
        pivot_in_laser = np.array([float(geo["turn_pivot_forward_m"]), float(geo["turn_pivot_left_m"])])
        self.laser_from_pivot = -pivot_in_laser
        # 假場地的牆都是矮牆：碰撞用「低處」前緣（前輪），跟 Unity 一樣夾爪會伸到矮牆上方
        _f, b, l, r = (float(v) for v in geo["footprint_m"])
        f = float(geo.get("footprint_low_front_m", _f))
        xs = np.linspace(-b, f, 25)
        ys = np.linspace(-r, l, 15)
        self.perimeter = np.array([(x, -r) for x in xs] + [(x, l) for x in xs] +
                                  [(-b, y) for y in ys] + [(f, y) for y in ys])   # laser 座標
        self.cfg["log"]["save_scans"] = False
        self.cfg["log"]["save_images"] = False
        self.run_dir = Path(tempfile.mkdtemp(prefix="fake_robot_"))
        self.log = logging.getLogger(f"fake.{id(self)}")
        if not self.log.handlers:
            h = logging.StreamHandler()
            h.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"))
            self.log.addHandler(h)
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        x, y, yaw = start                          # start = laser 位姿
        self.yaw = yaw
        self.pivot = np.array([x, y]) - _rot(yaw) @ self.laser_from_pivot
        self.odom_pivot = self.pivot.copy()
        self.odom_yaw = yaw
        self.rate_scale, self.speed_scale = rate_scale, speed_scale
        # 台階：[(x1, y1, x2, y2, 最低通過速度 m/s), ...]
        self.steps = [tuple(float(v) for v in st) for st in (steps or [])]
        self.step_blocked = 0                      # 被台階擋住的步數（測試用）
        # 升高區：[(xmin, xmax, ymin, ymax), ...]；tall_walls：walls 裡哪幾面牆比較高（索引）
        self.high_zones = [tuple(float(v) for v in z) for z in (high_zones or [])]
        self.tall_walls = list(tall_walls or [])
        # 禁止區（LiDAR 看不到、但車身不能碰的矮障礙物，例如橋尾坡道）：[(x0, x1, y0, y1), ...]
        # 不擋車，只計數：laser 離禁止區 > 0.35 m（車子不是正在上下橋）時，車身任何一點進到禁止區 → forbidden_hits += 1
        self.forbidden_boxes = [tuple(float(v) for v in b) for b in (forbidden_boxes or [])]
        self.forbidden_hits = 0
        self.max_speed_on_step = 0.0
        self.cmd = (0.0, 0.0)
        self.cmd_time = 0.0
        self.blocked_steps = 0
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._physics, daemon=True)
        self._thread.start()
        self._scan_count = 0
        self.last_scan = None

    # ---------- 幾何 ----------
    def laser_pose(self, pivot=None, yaw=None):
        pivot = self.pivot if pivot is None else pivot
        yaw = self.yaw if yaw is None else yaw
        p = pivot + _rot(yaw) @ self.laser_from_pivot
        return p, yaw

    def collides(self, pivot, yaw):
        """車身矩形的邊（取樣點）離任何牆線段 < 1 cm → 碰撞。"""
        laser, _ = self.laser_pose(pivot, yaw)
        pts = self.perimeter @ _rot(yaw).T + laser
        a, b = self.walls[:, :2], self.walls[:, 2:]
        ab = b - a
        ap = pts[:, None, :] - a[None, :, :]
        t = np.clip(np.einsum("pwj,wj->pw", ap, ab) / np.einsum("wj,wj->w", ab, ab), 0, 1)
        closest = a[None] + ab[None] * t[..., None]
        d = np.linalg.norm(pts[:, None, :] - closest, axis=2)
        return bool((d < 0.01).any())

    def blocked_by_step(self, pivot_from, pivot_to, yaw, v):
        """前進時，任一個輪子點從台階線一側跨到另一側，且速度 < 門檻 → 擋住。"""
        if v <= 0 or not self.steps:
            return False
        fwd = np.array([math.cos(yaw), math.sin(yaw)])
        a_laser, _ = self.laser_pose(pivot_from, yaw)
        b_laser, _ = self.laser_pose(pivot_to, yaw)
        for x1, y1, x2, y2, vmin in self.steps:
            p1, p2 = np.array([x1, y1]), np.array([x2, y2])
            e = p2 - p1
            for w in self.WHEEL_POINTS:
                a, b = a_laser + w * fwd, b_laser + w * fwd
                side_a = e[0] * (a[1] - p1[1]) - e[1] * (a[0] - p1[0])
                side_b = e[0] * (b[1] - p1[1]) - e[1] * (b[0] - p1[0])
                t = float(np.dot(b - p1, e) / np.dot(e, e))
                if side_a * side_b <= 0 and side_a != side_b and 0 <= t <= 1:
                    if v < vmin:
                        return True
                    self.max_speed_on_step = max(self.max_speed_on_step, v)
        return False

    def check_forbidden(self):
        if not self.forbidden_boxes:
            return
        laser, yaw = self.laser_pose()
        pts = self.perimeter @ _rot(yaw).T + laser
        for x0, x1, y0, y1 in self.forbidden_boxes:
            dx = max(x0 - laser[0], 0, laser[0] - x1)
            dy = max(y0 - laser[1], 0, laser[1] - y1)
            if math.hypot(dx, dy) <= 0.35:
                continue
            inside = (pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1)
            if inside.any():
                self.forbidden_hits += 1

    # ---------- 物理 ----------
    def _physics(self):
        dt = 0.02
        while not self._stop.is_set():
            with self.lock:
                v, w = self.cmd if time.monotonic() - self.cmd_time < 0.5 else (0.0, 0.0)
                v *= self.speed_scale
                w *= self.rate_scale
                if w:
                    self.odom_yaw += w * dt                    # odom yaw：指令累加（跟 Unity 一樣）
                    new_yaw = self.yaw + w * dt
                    if not self.collides(self.pivot, new_yaw):
                        self.yaw = new_yaw
                    else:
                        self.blocked_steps += 1
                if v:
                    step = v * dt * np.array([math.cos(self.yaw), math.sin(self.yaw)])
                    if self.blocked_by_step(self.pivot, self.pivot + step, self.yaw, v):
                        self.step_blocked += 1
                    elif not self.collides(self.pivot + step, self.yaw):
                        self.pivot = self.pivot + step
                        self.odom_pivot = self.odom_pivot + step   # odom 位置：實際位移
                    else:
                        self.blocked_steps += 1
                self.check_forbidden()
            time.sleep(dt)

    # ---------- Robot 介面 ----------
    def drive(self, linear, angular=0.0):
        lim_v, lim_w = float(self.cfg["drive"]["max_linear_mps"]), float(self.cfg["drive"]["max_angular_radps"])
        with self.lock:
            self.cmd = (max(-lim_v, min(lim_v, linear)), max(-lim_w, min(lim_w, angular)))
            self.cmd_time = time.monotonic()

    def set_arm(self, axis1=None, axis2=None, gripper=None):
        """假手臂：只記錄（不模擬夾取）。"""
        self.arm_cmds = getattr(self, "arm_cmds", []) + [(axis1, axis2, gripper)]
        return None

    def stop(self):
        with self.lock:
            self.cmd = (0.0, 0.0)

    def drive_for(self, linear, angular, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.drive(linear, angular)
            time.sleep(0.05)
        self.stop()

    def get_lidar(self, quiet=False):
        with self.lock:
            laser, yaw = self.laser_pose()
            odom_laser, odom_yaw = self.laser_pose(self.odom_pivot, self.odom_yaw)
        angles = np.array([wrap_rad(math.radians(-180 + 2 * i)) for i in range(180)])
        dirs = np.stack([np.cos(yaw + angles), np.sin(yaw + angles)], axis=1)
        walls = self.walls
        if any(x0 <= laser[0] <= x1 and y0 <= laser[1] <= y1 for x0, x1, y0, y1 in self.high_zones):
            walls = self.walls[self.tall_walls] if self.tall_walls else self.walls[:0]   # 升高：只看得到高牆
        a, b = walls[:, :2], walls[:, 2:]
        e = b - a
        ranges = np.full(len(angles), 10.0)
        for k, d in enumerate(dirs):
            den = d[0] * e[:, 1] - d[1] * e[:, 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                diff = a - laser
                t = (diff[:, 0] * e[:, 1] - diff[:, 1] * e[:, 0]) / den
                u = (diff[:, 0] * d[1] - diff[:, 1] * d[0]) / den
            ok = (np.abs(den) > 1e-9) & (t > 0.05) & (u >= 0) & (u <= 1)
            if len(walls) and ok.any():
                ranges[k] = min(10.0, float(t[ok].min()))
        ranges += np.random.normal(0, 0.003, len(ranges))       # 一點雜訊
        self._scan_count += 1
        scan = LidarScan(stamp=time.time(), index=self._scan_count, ranges=ranges.tolist(),
                         hits=(ranges < 9.99).tolist(), angles_deg=np.degrees(angles).tolist(),
                         raw_angles_deg=(-np.degrees(angles)).tolist(), min_range=0.05, max_range=10.0,
                         odom=Pose2D(float(odom_laser[0]), float(odom_laser[1]), wrap_rad(odom_yaw)),
                         debug_true_pose=Pose2D(float(laser[0]), float(laser[1]), wrap_rad(yaw)))
        self.last_scan = scan
        return scan

    def get_image_array(self, quiet=False):
        return np.zeros((480, 640, 3), np.uint8)

    def save_json(self, filename, data):
        path = self.run_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return path

    def true_pose(self):
        with self.lock:
            laser, yaw = self.laser_pose()
        return Pose2D(float(laser[0]), float(laser[1]), wrap_rad(yaw))

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1)
