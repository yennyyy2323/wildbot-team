"""感知工具：LiDAR 淨空檢查、掃描比對量轉角、牆線角度、目標偵測介面。

座標：LiDAR 點都在「laser 座標」— x = 前方（夾爪方向），y = 左方，單位 m。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.spatial import cKDTree


def scan_points(scan):
    """LidarScan → numpy (N, 2) 點（laser 座標）。"""
    pts = scan.points()
    return np.asarray(pts, dtype=float).reshape(-1, 2)


# ---------------------------------------------------------------- 淨空
def front_extent(geo, low=False):
    """車頭前緣在 laser 前方多遠。
    low=False（預設，保守）：最凸出的部位（夾爪，比矮牆高）；
    low=True：低處（前輪 / 車身），只在確定障礙物是矮牆時用（例如停進藍色區）。"""
    f = float(geo["footprint_m"][0])
    if low:
        f = float(geo.get("footprint_low_front_m", f))
    return f


def footprint(geo, low=False):
    """車身矩形（laser 座標）：(前, 後, 左, 右) 各延伸幾公尺 → (x_min, x_max, y_min, y_max)。"""
    _f, b, l, r = (float(v) for v in geo["footprint_m"])
    return -b, front_extent(geo, low), -r, l


def _outside_distance(pts, rect):
    """每個點到矩形的距離（在矩形內 = 0）。"""
    x0, x1, y0, y1 = rect
    dx = np.maximum(np.maximum(x0 - pts[:, 0], 0), pts[:, 0] - x1)
    dy = np.maximum(np.maximum(y0 - pts[:, 1], 0), pts[:, 1] - y1)
    return np.hypot(dx, dy)


def turn_clearance(scan, geo, angle_rad, margin_m=0.0, step_deg=5.0, low=False, extra_pts=None):
    """原地轉 angle_rad 之前檢查：車身矩形繞「轉軸」轉過整個角度，途中會不會碰到 LiDAR 點。

    轉軸相對 laser：geometry.turn_pivot_forward_m / turn_pivot_left_m（sim 實測右方 0.29 m）。
    做法：車身繞 P 轉 θ ⇔ 障礙物點反向繞 P 轉 -θ，再看有沒有落進原本的矩形。
    low：車頭用低處前緣（只在確定周圍都是矮牆時用）。
    extra_pts：額外的障礙物點（laser 座標，N×2），例如 LiDAR 看不到的矮障礙物（橋尾坡道）。
    回傳 (可以轉, 途中最近距離 m, 安全距離 m)。
    """
    pts = scan_points(scan)
    if extra_pts is not None and len(extra_pts):
        pts = np.vstack([pts, np.asarray(extra_pts, dtype=float).reshape(-1, 2)])
    if len(pts) == 0:
        return True, math.inf, margin_m
    rect = footprint(geo, low)
    p = np.array([float(geo["turn_pivot_forward_m"]), float(geo["turn_pivot_left_m"])])
    n = max(2, int(abs(math.degrees(angle_rad)) / step_deg) + 2)
    worst = math.inf
    for theta in np.linspace(0.0, angle_rad, n):
        moved = (pts - p) @ _rot(-theta).T + p
        worst = min(worst, float(_outside_distance(moved, rect).min()))
    return worst >= margin_m, worst, margin_m


# ---------------------------------------------------------------- 掃描比對（ICP）
def _rot(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


def _normals(pts, tree, k=5):
    """每個點的法向量（用附近 k 個點做 PCA）；點太散（不像直線）的法向量品質低。"""
    _, idx = tree.query(pts, k=min(k, len(pts)))
    normals = np.zeros_like(pts)
    good = np.zeros(len(pts), bool)
    for i, nb in enumerate(idx):
        q = pts[nb] - pts[nb].mean(axis=0)
        w, v = np.linalg.eigh(q.T @ q)
        normals[i] = v[:, 0]                       # 最小特徵值方向 = 法向量
        good[i] = w[0] < 0.2 * max(w[1], 1e-12)    # 附近的點夠像一條線
    return normals, good


def icp_2d(src, dst, theta0=0.0, t0=(0.0, 0.0), iters=25, max_dist=0.3):
    """點到線（point-to-line）ICP：找剛體變換 (R, t) 讓 R·src + t ≈ dst。回傳 (theta, t, 內點比例)。

    src = 新的掃描、dst = 舊的掃描（都在各自的 laser 座標）。
    theta = laser 從舊到新「逆時針轉了多少」（rad）。
    用點到線而不是點到點：LiDAR 每條射線角度固定，轉一點點時點會「沿著牆滑動」，
    點到點 ICP 會低估小角度；點到線只懲罰垂直牆面的誤差，比較準。
    """
    if len(src) < 10 or len(dst) < 10:
        return theta0, np.asarray(t0, float), 0.0
    tree = cKDTree(dst)
    normals, good = _normals(dst, tree)
    theta, t = float(theta0), np.asarray(t0, dtype=float)
    dist_limit = max_dist
    inlier = 0.0
    for _ in range(iters):
        moved = src @ _rot(theta).T + t
        d, idx = tree.query(moved)
        mask = (d < dist_limit) & good[idx]
        if mask.sum() < 8:
            break
        p, q, n = moved[mask], dst[idx[mask]], normals[idx[mask]]
        # 線性化：小增量 (dθ, dx, dy)，誤差 = ((p + dθ·J(p) + dt) - q)·n
        jp = np.stack([-p[:, 1], p[:, 0]], axis=1)              # ∂(R p)/∂θ
        a = np.stack([(jp * n).sum(axis=1), n[:, 0], n[:, 1]], axis=1)
        b = -((p - q) * n).sum(axis=1)
        delta, *_ = np.linalg.lstsq(a, b, rcond=None)
        dtheta, dt = float(delta[0]), delta[1:]
        # 增量套在「已經移動過的點」上：新的 R = R(dθ)·R，新的 t = R(dθ)·t + dt
        theta += dtheta
        t = _rot(dtheta) @ t + dt
        dist_limit = max(0.05, dist_limit * 0.7)      # 越來越嚴格，排除錯配
        inlier = float((d < 0.05).mean())
        if abs(dtheta) < 1e-5 and np.linalg.norm(dt) < 1e-5:
            break
    return theta, t, inlier


class ScanYawTracker:
    """閉迴路轉向的角度量測：相鄰兩次掃描做 ICP，累加轉角。

    初始猜測用「轉軸模型」：laser 繞轉軸轉 θ 時，新 laser 原點在舊座標 = P + R(θ)(-P)。
    """

    MIN_QUALITY = 0.3

    def __init__(self, geo):
        self.pivot = np.array([float(geo["turn_pivot_forward_m"]), float(geo["turn_pivot_left_m"])])
        self.prev = None
        self.total = 0.0
        self.quality = 1.0
        self._pending_rot = 0.0       # 上次成功比對之後，指令累積的轉角（當初始猜測）
        self._pending_fwd = 0.0       # 上次成功比對之後，指令累積的前進距離

    def reset(self, scan):
        self.prev = scan_points(scan)
        self.total = 0.0
        self.quality = 1.0
        self._pending_rot = self._pending_fwd = 0.0

    def update(self, scan, guess_rad=0.0, guess_forward_m=0.0):
        """回傳 (累計轉角 rad, 這次比對品質 0~1, 這次是否有效)。

        guess_rad / guess_forward_m = 這段時間指令大約轉了多少 / 走了多少（初始猜測，會累積到下次成功比對）。
        """
        self._pending_rot += guess_rad
        self._pending_fwd += guess_forward_m
        cur = scan_points(scan)
        p = self.pivot
        g = self._pending_rot
        t0 = p - _rot(g) @ p + _rot(g) @ np.array([self._pending_fwd, 0.0])
        theta, _t, q = icp_2d(cur, self.prev, theta0=g, t0=t0)
        self.quality = q
        valid = q >= self.MIN_QUALITY
        if valid:                    # 品質太差（空曠處點太少）就不更新基準，下次用累積的猜測再比
            self.total += theta
            self.prev = cur
            self._pending_rot = self._pending_fwd = 0.0
        return self.total, q, valid


# ---------------------------------------------------------------- 牆線
def wall_angle(scan, center_deg=0.0, half_width_deg=30.0, max_range_m=3.0):
    """擬合扇形內的點成一條直線（PCA），回傳 (牆的方向角 rad（laser 座標，-90°~90°）, 直線度 0~1, 點數)。

    車子要「平行」這面牆：轉 -angle；要「垂直面對」：轉 angle ± 90°。
    """
    pts = []
    for i in scan.valid_indices():
        a = scan.angles_deg[i]
        if abs((a - center_deg + 180) % 360 - 180) <= half_width_deg and scan.ranges[i] <= max_range_m:
            r = math.radians(a)
            pts.append((scan.ranges[i] * math.cos(r), scan.ranges[i] * math.sin(r)))
    if len(pts) < 5:
        return None, 0.0, len(pts)
    pts = np.asarray(pts)
    c = pts - pts.mean(axis=0)
    w, v = np.linalg.eigh(c.T @ c)
    direction = v[:, 1]                               # 最大特徵值的方向 = 直線方向
    linearity = float(1 - w[0] / max(w[1], 1e-9))
    ang = math.atan2(direction[1], direction[0])
    if ang > math.pi / 2:
        ang -= math.pi
    elif ang <= -math.pi / 2:
        ang += math.pi
    return ang, linearity, len(pts)


def wall_distance(scan, center_deg, half_width_deg=15.0, max_range_m=4.0):
    """扇形內的點擬合成直線，回傳 (laser 到這條牆的垂直距離 m, 牆的方向角 rad, 直線度, 點數)。

    垂直距離跟車子朝向無關（車子歪一點也量得準），適合用側牆量左右位置。點太少回傳 (None, None, 0, n)。
    """
    pts = []
    for i in scan.valid_indices():
        a = scan.angles_deg[i]
        if abs((a - center_deg + 180) % 360 - 180) <= half_width_deg and scan.ranges[i] <= max_range_m:
            r = math.radians(a)
            pts.append((scan.ranges[i] * math.cos(r), scan.ranges[i] * math.sin(r)))
    if len(pts) < 4:
        return None, None, 0.0, len(pts)
    pts = np.asarray(pts)
    mean = pts.mean(axis=0)
    c = pts - mean
    w, v = np.linalg.eigh(c.T @ c)
    d = v[:, 1]
    dist = abs(mean[0] * d[1] - mean[1] * d[0])           # 原點（laser）到直線的距離
    ang = math.atan2(d[1], d[0])
    if ang > math.pi / 2:
        ang -= math.pi
    elif ang <= -math.pi / 2:
        ang += math.pi
    return float(dist), ang, float(1 - w[0] / max(w[1], 1e-9)), len(pts)


# ---------------------------------------------------------------- 影像
def apply_camera_mask(image, geo):
    """把夾爪遮住的區域塗黑（geometry.camera_mask = [x0, y0, x1, y1] 比例）。回傳新影像。"""
    x0, y0, x1, y1 = geo.get("camera_mask", [0, 0, 0, 0])
    h, w = image.shape[:2]
    out = image.copy()
    out[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 0
    return out


@dataclass
class Detection:
    label: str
    bearing_deg: float      # 目標方位（左正，0 = 正前方），由畫面 x 位置換算
    cx: float               # 畫面中心 x（0~1）
    cy: float
    area: float             # 佔畫面比例
    conf: float = 1.0
    bbox: tuple = ()


class Detector(Protocol):
    """小熊 / 橋 / 門把各寫一個實作（顏色、輪廓或之後 YOLO）。"""
    def detect(self, image) -> list:
        ...


def pixel_to_bearing(cx_norm, hfov_deg=60.0):
    """畫面水平位置（0~1）→ 方位角（左正）。hfov 待用 Unity 相機設定確認。"""
    return (0.5 - cx_norm) * hfov_deg
