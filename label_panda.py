"""自動標註熊貓（產生 YOLO 訓練資料）。

⚠ 只用來「產生訓練資料」：用 debug 真實位置 + 場景檔裡熊貓的位置，把熊貓投影到每張照片上。
   任務程式（控制）完全不用 debug 真實位置。

步驟：
  1. 讀 collect_panda.py 收集的資料夾（detections.json 裡有每張照片的真實位置 + COCO 偵測結果）
  2. 相機參數校正：用 COCO 偶爾認出的 teddy bear 框（信心 ≥ 0.3）當觀測值，
     最小平方法擬合相機在 laser 座標的位置（前 / 左 / 高）、俯角、焦距、熊貓高度
  3. 每張照片：把每隻熊貓投影到畫面上；在投影位置附近找「熊貓顏色」（白 / 淡紫、低彩度、偏亮）的像素，
     用它們的外框當標註（修正投影誤差）；找不到就不標（可能被擋住）
  4. 輸出 YOLO 格式資料集：datasets/panda/images/{train,val}、labels/{train,val}、data.yaml
     以及 datasets/panda/preview.jpg（抽樣畫框，人工檢查用）

執行（在專案根目錄）：
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/label_panda.py logs/20261204_222630_collect_panda ...
（資料夾相對 wildbot_workspace/team/）
"""

import argparse
import json
import math
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

TEAM_DIR = Path(__file__).resolve().parent
W, H = 640, 480

# 熊貓位置（地圖座標，m）與底部高度（相對地面；綠熊貓比較高 0.26 m）
PANDAS = {"blue": (1.45, 0.80, 0.0), "orange": (1.45, -0.80, 0.0), "green": (0.10, -0.26, 0.26),
          "pink": (-1.37, -1.58, 0.0), "purple": (-1.67, 1.65, 0.0), "gray": (-0.15, 0.00, 0.0)}


# 會擋住視線的東西（俯視外框 [x0, x1, y0, y1]，跟 config/tasks.yaml field_task2_3 相同場地）：橋、兩顆骰子
BLOCKERS = [(0.11, 0.91, -1.01, 0.98), (-1.61, -0.80, 0.71, 1.51), (-1.21, -0.40, -1.50, -0.70)]


def _seg_hits_box(x1, y1, x2, y2, box, shrink=0.03):
    """線段 (x1,y1)→(x2,y2) 有沒有穿過矩形（兩端點不算在內，矩形內縮 shrink）。Liang–Barsky。"""
    bx0, bx1, by0, by1 = box[0] + shrink, box[1] - shrink, box[2] + shrink, box[3] - shrink
    dx, dy = x2 - x1, y2 - y1
    t0, t1 = 0.02, 0.98
    for p, q in ((-dx, x1 - bx0), (dx, bx1 - x1), (-dy, y1 - by0), (dy, by1 - y1)):
        if abs(p) < 1e-12:
            if q < 0:
                return False
            continue
        t = q / p
        if p < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return False
    return True


def occluded(pose, panda):
    """（簡化）從相機到熊貓的俯視視線穿過橋或骰子 → 當作被擋住，不標。"""
    return any(_seg_hits_box(pose[0], pose[1], panda[0], panda[1], b) for b in BLOCKERS)


def project(params, pose, panda):
    """熊貓（中心）投影到畫面。params = [cam_fwd, cam_left, cam_h, pitch, f, panda_h, base]。
    回傳 (u, v, 像素高, 深度 z_c)。"""
    cf, cl, ch, pitch, f, ph, base = params
    x, y, yaw = pose
    px, py, pz = panda
    dx, dy = px - x, py - y
    fwd = dx * math.cos(yaw) + dy * math.sin(yaw) - cf
    left = -dx * math.sin(yaw) + dy * math.cos(yaw) - cl
    up = (pz + base + ph / 2) - ch
    zc = fwd * math.cos(pitch) - up * math.sin(pitch)
    yc = -fwd * math.sin(pitch) - up * math.cos(pitch)
    xc = -left
    if zc <= 0.05:
        return None
    return W / 2 + f * xc / zc, H / 2 + f * yc / zc, f * ph / zc, zc


def load_runs(run_dirs):
    recs = []
    for d in run_dirs:
        d = (TEAM_DIR / d).resolve() if not Path(d).is_absolute() else Path(d)
        for r in json.loads((d / "detections.json").read_text(encoding="utf-8")):
            if r.get("true_xyyaw"):
                r["dir"] = d
                recs.append(r)
    return recs


def fit_camera(recs, x0):
    """用 COCO teddy bear 框擬合相機參數。"""
    obs = []
    for r in recs:
        for det in r["detections"]:
            if det["cls"] != "teddy bear" or det["conf"] < 0.3:
                continue
            x1, y1, x2, y2 = det["xyxy"]
            obs.append((r["true_xyyaw"], ((x1 + x2) / 2, (y1 + y2) / 2, y2 - y1)))
    print(f"擬合用的 teddy bear 框：{len(obs)} 個")

    def assoc(params):
        pairs = []
        for pose, (u, v, h) in obs:
            best = None
            for p in PANDAS.values():
                pr = project(params, pose, p)
                if pr is None:
                    continue
                d = math.hypot(pr[0] - u, pr[1] - v)
                if best is None or d < best[0]:
                    best = (d, p)
            if best and best[0] < 150:
                pairs.append((pose, best[1], u, v, h))
        return pairs

    params = np.array(x0, float)
    for _ in range(4):                         # 交替：配對 → 擬合
        pairs = assoc(params)

        def resid(p):
            out = []
            for pose, panda, u, v, h in pairs:
                pr = project(p, pose, panda)
                if pr is None:
                    out += [100, 100, 50]
                else:
                    out += [pr[0] - u, pr[1] - v, (pr[2] - h)]
            return np.array(out)
        sol = least_squares(resid, params, loss="soft_l1", f_scale=10,
                            bounds=([-0.4, -0.3, 0.05, -0.2, 150, 0.04, -0.1], [0.4, 0.3, 0.6, 0.8, 600, 0.3, 0.2]))
        params = sol.x
        err = np.abs(resid(params).reshape(-1, 3))
        print(f"  配對 {len(pairs)} 個，像素誤差中位數 u {np.median(err[:, 0]):.1f} v {np.median(err[:, 1]):.1f} "
              f"高 {np.median(err[:, 2]):.1f}；參數 {np.round(params, 3)}")
    return params


def panda_mask(img):
    """熊貓顏色：低彩度、偏亮（白）或淡紫（H 115~165、S < 120）。草地 / 平台彩度高，排除。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    white = (s < 45) & (v > 150)
    lav = (h >= 112) & (h <= 165) & (s >= 20) & (s < 130) & (v > 70)
    return ((white | lav) * 255).astype(np.uint8)


def refine_box(img, pr, margin=1.6):
    """在投影框附近（放大 margin 倍）找熊貓顏色像素，回傳精修後的框 (x1, y1, x2, y2) 或 None。"""
    u, v, ph, _ = pr
    bh = max(ph, 6)
    bw = bh * 0.75
    x1, x2 = int(u - bw * margin), int(u + bw * margin)
    y1, y2 = int(v - bh * margin), int(v + bh * margin)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    m = panda_mask(img[y1:y2, x1:x2])
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    # 取離投影中心最近、面積夠大的那塊
    cx, cy = u - x1, v - y1
    best = None
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < max(6, 0.08 * bw * bh):
            continue
        d = math.hypot(cent[i][0] - cx, cent[i][1] - cy)
        if best is None or d < best[0]:
            best = (d, i)
    if best is None or best[0] > 1.2 * bh:
        return None
    i = best[1]
    bx, by, bw2, bh2 = stats[i, :4]
    # 熊貓身上有淡紫色；白灰色的石頭 / 骰子沒有 → 這塊裡淡紫色要夠多
    sub = cv2.cvtColor(img[y1 + by:y1 + by + bh2, x1 + bx:x1 + bx + bw2], cv2.COLOR_BGR2HSV)
    lav = (sub[..., 0] >= 112) & (sub[..., 0] <= 165) & (sub[..., 1] >= 20) & (sub[..., 2] > 70)
    if lav.mean() < 0.10:
        return None
    # 合併附近同色的小塊（頭 / 身體分開時）
    xs1, ys1, xs2, ys2 = bx, by, bx + bw2, by + bh2
    for j in range(1, n):
        if j == i or stats[j, cv2.CC_STAT_AREA] < 4:
            continue
        jx, jy, jw, jh = stats[j, :4]
        if jx < xs2 + 0.3 * bh and jx + jw > xs1 - 0.3 * bh and jy < ys2 + 0.3 * bh and jy + jh > ys1 - 0.3 * bh:
            xs1, ys1, xs2, ys2 = min(xs1, jx), min(ys1, jy), max(xs2, jx + jw), max(ys2, jy + jh)
    box = (x1 + xs1 - 1, y1 + ys1 - 1, x1 + xs2 + 1, y1 + ys2 + 1)
    # 合理性：精修後的高度不能跟投影差太多
    hh = box[3] - box[1]
    if not 0.35 * bh <= hh <= 2.2 * bh:
        return None
    return box


def main():
    parser = argparse.ArgumentParser(description="自動標註熊貓 → YOLO 資料集")
    parser.add_argument("runs", nargs="+", help="collect_panda 的 log 資料夾（相對 team/）")
    parser.add_argument("--out", default=str(TEAM_DIR / "datasets" / "panda"))
    parser.add_argument("--max-dist", type=float, default=2.5, help="超過這個距離的熊貓不標（太小）")
    parser.add_argument("--val", type=float, default=0.15)
    args = parser.parse_args()

    recs = load_runs(args.runs)
    print(f"照片 {len(recs)} 張")
    # 初始猜測：相機在 laser 前 0.0 / 左 0 / 高 0.25 m，俯角 10°，焦距 313（垂直 FOV 75°），熊貓高 0.10 m
    params = fit_camera(recs, [0.0, 0.0, 0.25, math.radians(10), 313, 0.10, 0.0])
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    random.seed(0)
    n_img = n_box = n_proj = 0
    preview = []
    for k, r in enumerate(recs):
        img = cv2.imread(str(r["dir"] / r["image"]))
        if img is None:
            continue
        boxes = []
        for name, p in PANDAS.items():
            pr = project(params, r["true_xyyaw"], p)
            if pr is None or pr[3] > args.max_dist or pr[3] < 0.15:
                continue
            if occluded(r["true_xyyaw"], p):
                continue
            u, v = pr[0], pr[1]
            if not (-20 < u < W + 20 and -20 < v < H + 20):
                continue
            n_proj += 1
            box = refine_box(img, pr)
            if box:
                boxes.append(box)
        split = "val" if random.random() < args.val else "train"
        stem = f"{r['dir'].name}_{Path(r['image']).stem}"
        cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), img)
        with open(out / "labels" / split / f"{stem}.txt", "w") as fh:
            for x1, y1, x2, y2 in boxes:
                fh.write(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
        n_img += 1
        n_box += len(boxes)
        if boxes and len(preview) < 48 and k % 7 == 0:
            vis = img.copy()
            for x1, y1, x2, y2 in boxes:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            preview.append(cv2.resize(vis, (320, 240)))
    (out / "data.yaml").write_text(f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: panda\n",
                                   encoding="utf-8")
    json.dump({"camera_params": [float(v) for v in params],
               "names": ["cam_fwd", "cam_left", "cam_h", "pitch_rad", "f_px", "panda_h", "base"]},
              open(out / "camera_fit.json", "w"), indent=2)
    if preview:
        while len(preview) % 6:
            preview.append(np.zeros_like(preview[0]))
        rows = [np.hstack(preview[i:i + 6]) for i in range(0, len(preview), 6)]
        cv2.imwrite(str(out / "preview.jpg"), np.vstack(rows))
    print(f"完成：{n_img} 張照片，投影到畫面內 {n_proj} 次，標出 {n_box} 個框 → {out}")


if __name__ == "__main__":
    main()
