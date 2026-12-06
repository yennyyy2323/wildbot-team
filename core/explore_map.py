"""巡視用的格子地圖（任務 1 巡視模式：不靠事先知道的場地圖，邊走邊建）。

一張地圖（每格 cell_m，預設 5 cm）同時記三件事：
  1. 障礙物（LiDAR）：每條射線「打到之前」的格子是空地、「打到的那格」是障礙物，用 log-odds 累加
     （同一格看到很多次才確定，偶爾一條雜訊不會亂畫牆）。
  2. 已巡視（相機）：相機視野內、距離 rmin～rmax、視線沒被障礙物擋住的格子 → seen = True。
     熊貓放在地上，所以「空地而且還沒巡視」的格子就是「可能還有熊貓、還沒看過」的地方。
  3. 額外障礙物：LiDAR 看不到的矮東西（熊貓、設定檔裡的禁止區，例如橋），規劃路線時當成障礙物。

用途：
  - choose_viewpoint：挑下一個巡視點 = 「能看到最多還沒巡視的空地」、離車子近、而且開得到（A* / Dijkstra）
  - plan / path_cells / simplify：在障礙物地圖上找路，再簡化成幾段直線
  - match_scan：把現在的 LiDAR 掃描對齊地圖，修正 odom 位置 / 朝向的累積誤差
  - render：畫成俯視圖存到 log（灰 = 不知道、白 = 空地、綠 = 已巡視、黑 = 障礙物）

座標：地圖座標（m），格子 (i, j) = (x 方向, y 方向)。
"""

from __future__ import annotations

import heapq
import math

import numpy as np
from scipy import ndimage

L_FREE, L_OCC = -0.7, 0.9          # 每次看到「空地 / 障礙物」加多少 log-odds（看到一次就算數；空地又被打到 → 回到「不知道」）
L_MIN, L_MAX = -4.0, 4.0
OCC_TH, FREE_TH = 0.6, -0.6        # 超過 OCC_TH = 障礙物；低於 FREE_TH = 空地；中間 = 不知道
SQ2 = math.sqrt(2.0)


class ExploreMap:
    def __init__(self, center_xy, size_m=9.0, cell_m=0.05):
        self.res = float(cell_m)
        self.n = int(round(float(size_m) / self.res))
        self.x0 = float(center_xy[0]) - self.n * self.res / 2
        self.y0 = float(center_xy[1]) - self.n * self.res / 2
        self.lo = np.zeros((self.n, self.n), np.float32)      # LiDAR log-odds
        self.seen = np.zeros((self.n, self.n), bool)          # 相機巡視過
        self.keepout = np.zeros((self.n, self.n), bool)       # 設定檔的禁止區（例如橋）
        self.view_block = np.zeros((self.n, self.n), bool)    # 會擋相機視線的禁止區（橋比相機高）
        self.block_list = []                                  # [(x, y, 半徑)]：熊貓等矮障礙物
        self.blocks = np.zeros((self.n, self.n), bool)
        self.view_blocks = np.zeros((self.n, self.n), bool)    # 擋相機視線的熊貓（比 blocks 小）
        self._occ_cache = None

    # ---------- 座標 ----------
    def cell(self, x, y):
        return int(math.floor((x - self.x0) / self.res)), int(math.floor((y - self.y0) / self.res))

    def xy(self, i, j):
        return self.x0 + (i + 0.5) * self.res, self.y0 + (j + 0.5) * self.res

    def inside(self, i, j):
        return 0 <= i < self.n and 0 <= j < self.n

    def _cells(self, xs, ys):
        """很多點 → 格子索引（ii, jj）和「在地圖內」的遮罩。"""
        ii = np.floor((np.asarray(xs) - self.x0) / self.res).astype(int)
        jj = np.floor((np.asarray(ys) - self.y0) / self.res).astype(int)
        ok = (ii >= 0) & (ii < self.n) & (jj >= 0) & (jj < self.n)
        return ii, jj, ok

    # ---------- 地圖內容 ----------
    def add_keepout_box(self, x0, x1, y0, y1, blocks_view=False):
        """禁止區（俯視矩形）：LiDAR 看不到、但車子不能進去的地方（例如橋和兩端坡道）。
        blocks_view：也擋相機視線（橋的平台比相機高，後面的地板看不到）。"""
        i0, j0 = self.cell(x0, y0)
        i1, j1 = self.cell(x1, y1)
        i0, i1 = sorted((max(0, i0), min(self.n - 1, i1)))
        j0, j1 = sorted((max(0, j0), min(self.n - 1, j1)))
        self.keepout[i0:i1 + 1, j0:j1 + 1] = True
        if blocks_view:
            self.view_block[i0:i1 + 1, j0:j1 + 1] = True
        self._occ_cache = None

    def _discs(self, items):
        out = np.zeros((self.n, self.n), bool)
        gx = self.x0 + (np.arange(self.n) + 0.5) * self.res
        gy = self.y0 + (np.arange(self.n) + 0.5) * self.res
        for x, y, r in items:
            i0, i1 = np.searchsorted(gx, [x - r, x + r])
            j0, j1 = np.searchsorted(gy, [y - r, y + r])
            if i1 <= i0 or j1 <= j0:
                continue
            X, Y = np.meshgrid(gx[i0:i1], gy[j0:j1], indexing="ij")
            out[i0:i1, j0:j1] |= (X - x) ** 2 + (Y - y) ** 2 <= r * r
        return out

    def set_blocks(self, items, view_radius_m=0.0):
        """矮障礙物（熊貓）：[(x, y, 半徑), ...]，每次整份重設。
        view_radius_m > 0：熊貓也擋相機視線（Unity 實測：橘熊貓剛好躲在藍熊貓後面，認不出來），
        後面的地板就不算看過 → 之後會換個角度再看。"""
        self.block_list = [tuple(float(v) for v in it) for it in items]
        self.blocks = self._discs(self.block_list)
        self.view_blocks = self._discs([(x, y, view_radius_m) for x, y, _r in self.block_list]) \
            if view_radius_m > 0 else np.zeros((self.n, self.n), bool)
        self._occ_cache = None

    def lidar_occupied(self):
        return self.lo > OCC_TH

    def occupied(self):
        """規劃用的障礙物 = LiDAR 障礙物 + 禁止區 + 矮障礙物。"""
        return self.lidar_occupied() | self.keepout | self.blocks

    def free(self):
        return (self.lo < FREE_TH) & ~self.occupied()

    def clearance(self):
        """每一格離最近障礙物多遠（m）。有快取：地圖改了才重算。"""
        if self._occ_cache is None:
            occ = self.occupied()
            self._occ_cache = ndimage.distance_transform_edt(~occ) * self.res if occ.any() \
                else np.full((self.n, self.n), 99.0)
        return self._occ_cache

    # ---------- 1. LiDAR → 障礙物 / 空地 ----------
    def insert_scan(self, x, y, yaw, scan, max_range_m=6.0):
        """把一次 LiDAR 掃描畫進地圖（x, y, yaw = laser 在地圖上的位姿）。
        沒打到東西的射線不畫空地（可能是 LiDAR 高過矮牆，不代表那邊真的是空地）。"""
        idx = [i for i in scan.valid_indices() if scan.ranges[i] <= max_range_m]
        if not idx:
            return 0
        r = np.array([scan.ranges[i] for i in idx])
        a = yaw + np.radians([scan.angles_deg[i] for i in idx])
        c, s = np.cos(a), np.sin(a)
        step = self.res * 0.5
        t = np.arange(0.0, r.max(), step)
        mask = t[None, :] < (r[:, None] - self.res)          # 打到之前的那段 = 空地
        px = (x + t[None, :] * c[:, None])[mask]
        py = (y + t[None, :] * s[:, None])[mask]
        ii, jj, ok = self._cells(px, py)
        flat = np.unique(ii[ok] * self.n + jj[ok])            # 同一次掃描每格只算一次
        self.lo.flat[flat] += L_FREE
        ii, jj, ok = self._cells(x + r * c, y + r * s)
        flat = np.unique(ii[ok] * self.n + jj[ok])
        self.lo.flat[flat] += L_OCC
        np.clip(self.lo, L_MIN, L_MAX, out=self.lo)
        self._occ_cache = None
        return len(idx)

    # ---------- 2. 相機 → 已巡視 ----------
    def ray_cells(self, x, y, angles, rmin, rmax):
        """從 (x, y) 沿每個角度往外走，回傳看得到（距離在 rmin～rmax、沒被障礙物擋住）的格子平坦索引。
        擋視線的：LiDAR 看到的牆、骰子、blocks_view 的禁止區（橋、骰子外框）、已知的熊貓（view_blocks）。"""
        angles = np.asarray(angles, float)
        t = np.arange(self.res * 0.5, rmax, self.res * 0.5)
        px = x + t[None, :] * np.cos(angles)[:, None]
        py = y + t[None, :] * np.sin(angles)[:, None]
        ii, jj, ok = self._cells(px, py)
        occ = self.lidar_occupied() | self.view_block | self.view_blocks
        hit = np.ones_like(ok)                               # 出了地圖 = 當作被擋住
        hit[ok] = occ[ii[ok], jj[ok]]
        blocked = np.maximum.accumulate(hit, axis=1)
        vis = ok & ~blocked & (t[None, :] >= rmin)
        return np.unique(ii[vis] * self.n + jj[vis])

    def mark_seen(self, x, y, heading, half_fov_deg, rmin, rmax):
        """拍一張照片：相機視野內看得到的格子標成已巡視。回傳新增的已巡視面積（m²，只算空地）。"""
        n_rays = max(3, int(2 * half_fov_deg) + 1)
        angles = heading + np.radians(np.linspace(-half_fov_deg, half_fov_deg, n_rays))
        flat = self.ray_cells(x, y, angles, rmin, rmax)
        free = self.free().flat[flat]
        new = int(np.count_nonzero(free & ~self.seen.flat[flat]))
        self.seen.flat[flat] = True
        return new * self.res ** 2

    def targets(self):
        """還沒巡視的空地（可能還有熊貓的地方）。"""
        return self.free() & ~self.seen

    def gain(self, x, y, rmin, rmax, heading=None, half_fov_deg=None, targets=None):
        """在 (x, y) 拍照（heading = None：轉一整圈）能新看到多少還沒巡視的空地（m²）。"""
        if heading is None:
            angles = np.radians(np.arange(0.0, 360.0, 2.0))
        else:
            n_rays = max(3, int(2 * half_fov_deg) + 1)
            angles = heading + np.radians(np.linspace(-half_fov_deg, half_fov_deg, n_rays))
        tg = self.targets() if targets is None else targets
        flat = self.ray_cells(x, y, angles, rmin, rmax)
        return float(np.count_nonzero(tg.flat[flat])) * self.res ** 2

    def coverage(self):
        """(已巡視的空地 m², 全部空地 m²)。"""
        free = self.free()
        return (float(np.count_nonzero(free & self.seen)) * self.res ** 2,
                float(np.count_nonzero(free)) * self.res ** 2)

    # ---------- 3. 找路 ----------
    def passable(self, clear_m, escape=None):
        """車子可以走的格子：空地、而且離障礙物至少 clear_m。
        escape = (x, y, 半徑, 最小淨空) 或這種清單：起點附近（貼牆）、車子現在的位置附近放寬淨空，車子才離得開、回得去。"""
        cl = self.clearance()
        ok = self.free() & (cl >= clear_m)
        if escape is not None:
            gx = self.x0 + (np.arange(self.n) + 0.5) * self.res
            gy = self.y0 + (np.arange(self.n) + 0.5) * self.res
            X, Y = np.meshgrid(gx, gy, indexing="ij")
            occ = self.occupied()
            for ex, ey, er, ec in ([escape] if isinstance(escape[0], (int, float)) else escape):
                near = (X - ex) ** 2 + (Y - ey) ** 2 <= er * er
                ok |= near & ~occ & (cl >= ec)
        return ok

    def plan(self, start_xy, passable):
        """Dijkstra（8 方向）：從起點到每一格的路徑長（m，到不了 = inf）和上一格（平坦索引）。"""
        n = self.n
        dist = np.full(n * n, np.inf)
        parent = np.full(n * n, -1, np.int64)
        si, sj = self.cell(*start_xy)
        if not self.inside(si, sj):
            return dist.reshape(n, n), parent
        pas = passable.ravel().copy()
        start = si * n + sj
        pas[start] = True                                   # 車子現在站的格子一定算可以走
        dist[start] = 0.0
        heap = [(0.0, start)]
        steps = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, SQ2), (-1, 1, SQ2), (1, -1, SQ2), (1, 1, SQ2)]
        res = self.res
        while heap:
            d, k = heapq.heappop(heap)
            if d > dist[k]:
                continue
            i, j = divmod(k, n)
            for di, dj, w in steps:
                a, b = i + di, j + dj
                if a < 0 or a >= n or b < 0 or b >= n:
                    continue
                q = a * n + b
                if not pas[q]:
                    continue
                nd = d + w * res
                if nd < dist[q]:
                    dist[q] = nd
                    parent[q] = k
                    heapq.heappush(heap, (nd, q))
        return dist.reshape(n, n), parent

    def path_cells(self, parent, goal_ij):
        """從 plan() 的 parent 倒推路徑（起點 → 終點的格子清單）。到不了回傳 []。"""
        k = goal_ij[0] * self.n + goal_ij[1]
        out = []
        while k >= 0:
            out.append(divmod(int(k), self.n))
            k = parent[k]
        out.reverse()
        return out

    def line_ok(self, a_xy, b_xy, passable):
        """兩點之間的直線是不是每一格都可以走。"""
        L = math.hypot(b_xy[0] - a_xy[0], b_xy[1] - a_xy[1])
        m = max(2, int(L / (self.res * 0.5)) + 1)
        xs = np.linspace(a_xy[0], b_xy[0], m)
        ys = np.linspace(a_xy[1], b_xy[1], m)
        ii, jj, ok = self._cells(xs, ys)
        if not ok.all():
            return False
        pas = passable[ii, jj]
        pas[0] = True                                       # 起點那格不算（車子已經在那裡）
        return bool(pas.all())

    def simplify(self, cells, passable, max_leg_m=None):
        """格子路徑 → 幾個轉折點（地圖座標）：從目前點一直往後找「直線還走得通」的最遠點。"""
        if len(cells) < 2:
            return [self.xy(*c) for c in cells]
        pts = [self.xy(*c) for c in cells]
        out = [pts[0]]
        k = 0
        while k < len(pts) - 1:
            best = k + 1
            for m in range(len(pts) - 1, k, -1):
                if max_leg_m and math.hypot(pts[m][0] - pts[k][0], pts[m][1] - pts[k][1]) > max_leg_m:
                    continue
                if self.line_ok(pts[k], pts[m], passable):
                    best = m
                    break
            out.append(pts[best])
            k = best
        return out

    # ---------- 4. LiDAR 對齊地圖（修正 odom 誤差）----------
    def match_scan(self, x, y, yaw, scan, xy_range_m=0.12, xy_step_m=0.03, yaw_range_deg=4.0, yaw_step_deg=1.0,
                   max_range_m=6.0):
        """在 (x, y, yaw) 附近找讓 LiDAR 點最貼近地圖上障礙物的位姿。
        分數 = 每個點到最近障礙物格子的平均距離（截到 0.3 m）。回傳 (dx, dy, dyaw_rad, 原分數, 新分數) 或 None。"""
        occ = self.lidar_occupied()
        if np.count_nonzero(occ) < 40:
            return None
        dmap = np.minimum(ndimage.distance_transform_edt(~occ) * self.res, 0.3)
        pts = np.array([p for p, i in zip(scan.points(), scan.valid_indices())
                        if scan.ranges[i] <= max_range_m])
        if len(pts) < 20:
            return None
        offs = np.arange(-xy_range_m, xy_range_m + 1e-9, xy_step_m)
        OX, OY = np.meshgrid(offs, offs, indexing="ij")
        OX, OY = OX.ravel(), OY.ravel()

        def score(dyaw):
            c, s = math.cos(yaw + dyaw), math.sin(yaw + dyaw)
            wx = x + c * pts[:, 0] - s * pts[:, 1]
            wy = y + s * pts[:, 0] + c * pts[:, 1]
            ii, jj, ok = self._cells(wx[None, :] + OX[:, None], wy[None, :] + OY[:, None])
            d = np.full(ii.shape, 0.3)
            d[ok] = dmap[ii[ok], jj[ok]]
            # 只算最貼合的 70% 點（截尾平均）：開到新區域時，LiDAR 會打到地圖上還沒有的牆，
            # 那些點離已知障礙物很遠，全部平均會讓貼合變差 → 誤判成「對不上」、新區域畫不進地圖
            # （2026-12-07 Unity 巡視：場地中間每次都 0.07～0.10 被拒，西半邊一直是未知、巡視 65% 就結束）
            k = max(1, int(0.7 * d.shape[1]))
            return np.partition(d, k - 1, axis=1)[:, :k].mean(axis=1)

        base = float(score(0.0)[len(OX) // 2])               # 中間那個 = 沒有位移
        best = (base, 0.0, 0.0, 0.0)
        for dyaw_deg in np.arange(-yaw_range_deg, yaw_range_deg + 1e-9, yaw_step_deg):
            sc = score(math.radians(dyaw_deg))
            k = int(np.argmin(sc))
            if sc[k] < best[0] - 1e-6:
                best = (float(sc[k]), float(OX[k]), float(OY[k]), math.radians(dyaw_deg))
        return best[1], best[2], best[3], base, best[0]

    # ---------- 5. 畫圖 ----------
    def render(self, scale=3, trail=None, true_trail=None, viewpoints=None, pandas=None, robot=None, title=""):
        """俯視圖（BGR，上 = 地圖 +y、右 = +x）。
        trail：估計的路線 [(x, y)]；true_trail：Unity 真實路線（只給報告 / debug 對照）；
        viewpoints：巡視點 [(x, y)]；pandas：[(x, y, 顏色名稱或 None, 看到次數)]；robot：(x, y, yaw)。"""
        import cv2
        img = np.full((self.n, self.n, 3), 150, np.uint8)            # 不知道 = 灰
        free = self.free()
        img[free] = (255, 255, 255)                                   # 空地 = 白
        img[free & self.seen] = (190, 235, 190)                       # 已巡視 = 淡綠
        img[self.keepout] = (200, 200, 255)                           # 禁止區 = 淡紅
        img[self.lidar_occupied()] = (0, 0, 0)                        # 障礙物 = 黑
        img = np.ascontiguousarray(np.flipud(img.transpose(1, 0, 2)))  # (i, j) → 影像（列 = −y、行 = x）
        img = cv2.resize(img, (self.n * scale, self.n * scale), interpolation=cv2.INTER_NEAREST)

        def px(x, y):
            return (int((x - self.x0) / self.res * scale), int((self.n - (y - self.y0) / self.res) * scale))

        def poly(pts, color, thick):
            for a, b in zip(pts, pts[1:]):
                cv2.line(img, px(*a), px(*b), color, thick, cv2.LINE_AA)

        if true_trail:
            poly(true_trail, (200, 0, 200), 1)                        # 真實路線（紫，只供對照）
        if trail:
            poly(trail, (0, 0, 220), 2)                               # 估計路線（紅）
        for k, (x, y) in enumerate(viewpoints or []):
            cv2.circle(img, px(x, y), 6, (220, 120, 0), 2)
            cv2.putText(img, str(k), px(x + 0.06, y + 0.06), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 120, 0), 1)
        colors = {"blue": (255, 80, 0), "orange": (0, 140, 255)}
        for x, y, color, n in pandas or []:
            cv2.circle(img, px(x, y), 7, colors.get(color, (60, 60, 60)), -1)
            cv2.putText(img, f"{n}", px(x + 0.08, y - 0.04), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        if robot:
            x, y, yaw = robot
            cv2.circle(img, px(x, y), 5, (0, 0, 255), -1)
            cv2.line(img, px(x, y), px(x + 0.25 * math.cos(yaw), y + 0.25 * math.sin(yaw)), (0, 0, 255), 2)
        # 只留有資料的範圍（外加 0.3 m），9 × 9 m 的地圖大部分是沒去過的灰色
        known = (self.lo != 0) | self.keepout
        if known.any():
            ii, jj = np.nonzero(known)
            m = int(0.3 / self.res)
            c0, c1 = max(0, ii.min() - m) * scale, min(self.n, ii.max() + m + 1) * scale
            r0, r1 = (self.n - min(self.n, jj.max() + m + 1)) * scale, (self.n - max(0, jj.min() - m)) * scale
            img = np.ascontiguousarray(img[r0:r1, c0:c1])
        if title:
            cv2.putText(img, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 220), 1, cv2.LINE_AA)
        return img
