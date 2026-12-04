"""閉迴路基本動作。全部回傳 StepResult，結束時一定停車，每一輪都呼叫 ctx.check()（超時）。

- 轉向：一律用 LiDAR 掃描比對量角度（ScanYawTracker），轉之前先檢查轉軸周圍淨空。
  odom 的 yaw 只記錄在 log 裡做比較，不拿來控制（它是指令累加）。
- 直行：距離用 odom 位置（模擬器）；實機沒有 odom → 用 LiDAR 前 / 後距離變化。
"""

from __future__ import annotations

import math
import time

from robot import wrap_rad

from .monitors import CollisionGuard, StuckDetector, TurnStallDetector
from .perception import ScanYawTracker, turn_clearance, wall_angle
from .result import Fail, StepResult


def _sign(v):
    return 1.0 if v >= 0 else -1.0


# ---------------------------------------------------------------- 虛擬障礙物
def virtual_points(ctx, boxes, step_m=0.04):
    """地圖座標的矩形 [x0, x1, y0, y1]（LiDAR 看不到的矮障礙物，例如橋尾坡道）→ laser 座標的邊界點。
    用目前位姿估計（odom 位置 + ctx.heading）換算。"""
    pose = ctx.pose()
    if not boxes or pose is None:
        return None
    pts = []
    for x0, x1, y0, y1 in boxes:
        nx = max(2, int(abs(x1 - x0) / step_m) + 1)
        ny = max(2, int(abs(y1 - y0) / step_m) + 1)
        for i in range(nx):
            x = x0 + (x1 - x0) * i / (nx - 1)
            pts += [(x, y0), (x, y1)]
        for j in range(ny):
            y = y0 + (y1 - y0) * j / (ny - 1)
            pts += [(x0, y), (x1, y)]
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    return [((x - pose.x) * c + (y - pose.y) * s, -(x - pose.x) * s + (y - pose.y) * c) for x, y in pts]


# ---------------------------------------------------------------- 轉向
def turn_by(ctx, angle_deg, check_clearance=True, boxes=None, low=False):
    """原地轉 angle_deg 度（左正）。閉迴路：LiDAR 量到的角度到達目標才停。
    boxes：額外要避開的地圖矩形（LiDAR 看不到的矮障礙物），一起放進淨空檢查。
    low：周圍確定都是矮障礙物（矮牆、橋尾台階）時 True → 車頭用前輪前緣（夾爪會伸到它們上方）。"""
    mon, robot = ctx.mon, ctx.robot
    scan = ctx.scan()
    target = math.radians(angle_deg)
    if check_clearance:
        ok, nearest, need = turn_clearance(scan, ctx.geo, target, float(mon["turn_clear_margin_m"]),
                                           extra_pts=virtual_points(ctx, boxes), low=low)
        ctx.log.info("原地轉 %+.0f° 淨空檢查：途中最近 %.3f m（需要 %.2f m%s）", angle_deg, nearest, need,
                     "，車頭用前輪前緣" if low else "")
        if not ok:
            return StepResult.failure(Fail.NO_CLEARANCE,
                                      f"原地轉 {angle_deg:+.0f}° 途中車身離障礙物只剩 {nearest:.2f} m（需要 {need:.2f} m）",
                                      nearest_m=nearest, need_m=need, angle_deg=angle_deg)
    tol = math.radians(float(mon["turn_tol_deg"]))
    max_rate, min_rate = float(mon["turn_rate_radps"]), float(mon["turn_min_rate_radps"])
    tracker = ScanYawTracker(ctx.geo)
    tracker.reset(scan)
    stall = TurnStallDetector(mon)
    odom_yaw0 = scan.odom.yaw if scan.odom else None
    measured, last, low_quality = 0.0, time.monotonic(), 0
    try:
        while True:
            ctx.check()
            err = target - measured
            if abs(err) <= tol:
                break
            rate = _sign(err) * min(max_rate, max(min_rate, 1.5 * abs(err)))
            robot.drive(0.0, rate)
            time.sleep(ctx.dt)
            scan = ctx.scan()
            now = time.monotonic()
            measured, quality, valid = tracker.update(scan, guess_rad=rate * (now - last))
            last = now
            if not valid:
                low_quality += 1
                continue                       # 這次比對不可信：不拿來判斷卡住
            if stall.update(measured):
                ctx.add_turn(measured)
                return StepResult.failure(Fail.STUCK, f"轉向卡住：LiDAR 量到只轉了 {math.degrees(measured):.1f}°",
                                          measured_deg=math.degrees(measured))
    finally:
        robot.stop()
    ctx.add_turn(measured)
    odom_deg = (math.degrees(wrap_rad(scan.odom.yaw - odom_yaw0)) if scan.odom and odom_yaw0 is not None
                else None)
    detail = f"轉 {math.degrees(measured):+.1f}°（目標 {angle_deg:+.1f}°）"
    if odom_deg is not None:
        detail += f"，odom yaw {odom_deg:+.1f}°"
        if abs(odom_deg - math.degrees(measured)) > 10:
            ctx.log.warning("odom yaw 與 LiDAR 量到的轉角差 %.1f°（可能被擋住過）", odom_deg - math.degrees(measured))
    if low_quality:
        ctx.log.warning("轉向時有 %d 次掃描比對品質偏低（附近特徵太少）", low_quality)
    return StepResult.success(detail, measured_deg=math.degrees(measured), odom_deg=odom_deg,
                              low_quality_count=low_quality)


def turn_to_heading(ctx, heading_rad, allow_arc=True, boxes=None, low=False):
    """轉到地圖座標的朝向（用 ctx.heading 估計）。原地轉空間不夠時，改用邊走邊轉的弧線。"""
    angle = math.degrees(wrap_rad(heading_rad - ctx.heading))
    r = turn_by(ctx, angle, boxes=boxes, low=low)
    if r.reason == Fail.NO_CLEARANCE and allow_arc:
        ctx.log.info("原地轉空間不夠（%s）→ 改用弧線轉向", r.detail)
        return arc_turn(ctx, angle)
    return r


def arc_turn(ctx, angle_deg, speed=None, radius_m=None, laser_radius_m=None):
    """邊前進邊轉（弧線）angle_deg 度：靠牆時原地轉會掃到牆，改用這個。

    閉迴路：一樣用 LiDAR 掃描比對量轉角；前方 / 轉向外側太近就停（COLLISION）。
    radius_m：指令半徑（角速度 = 速度 / radius_m）。
    laser_radius_m：改成指定「laser 走的圓弧半徑」。遠端轉向繞右側的轉軸轉，轉的時候 laser 會往後退
      （左轉退 0.32·ω），所以 laser 實際半徑 = 指令半徑 + 轉軸左右偏移 × 轉向方向：
      左轉：laser 半徑 = 指令半徑 − 0.32；右轉：laser 半徑 = 指令半徑 + 0.32（轉軸在右 0.32 m 時）。
    """
    mon, robot = ctx.mon, ctx.robot
    speed = float(speed or mon.get("arc_speed_mps", 0.1))
    radius = float(radius_m or mon.get("arc_radius_m", 0.5))
    if laser_radius_m is not None:
        pivot_left = float(ctx.geo["turn_pivot_left_m"])
        radius = float(laser_radius_m) - _sign(angle_deg) * pivot_left
    target = math.radians(angle_deg)
    w_abs = speed / radius
    guard = CollisionGuard(mon, geo=ctx.geo)
    _f, _b, left_ext, right_ext = (float(v) for v in ctx.geo["footprint_m"])
    side_stop = float(mon.get("arc_side_stop_m", 0.12))
    scan = ctx.scan()
    tracker = ScanYawTracker(ctx.geo)
    tracker.reset(scan)
    # laser 半徑很小（幾乎繞 laser 轉）時 laser 位置不太動，不能用「位置沒變 = 卡住」→ 改看轉角有沒有增加
    spin_in_place = laser_radius_m is not None and float(laser_radius_m) < 0.1
    stall = TurnStallDetector(mon) if spin_in_place else StuckDetector(mon)
    measured, last = 0.0, time.monotonic()
    try:
        while abs(target - measured) > math.radians(float(mon["turn_tol_deg"])):
            ctx.check()
            err = target - measured
            hit = guard.check(scan, +1)
            # 轉向外側（左轉時是右邊）太近 → 停
            outer = (scan.sector_min(-120, -30) - right_ext) if err > 0 else (scan.sector_min(30, 120) - left_ext)
            if hit or outer < side_stop:
                ctx.add_turn(measured)
                return hit or StepResult.failure(Fail.COLLISION, f"弧線轉向外側只剩 {outer:.2f} m",
                                                 measured_deg=math.degrees(measured))
            w = _sign(err) * min(w_abs, max(float(mon["turn_min_rate_radps"]), 1.5 * abs(err)))
            v = speed * min(1.0, abs(w) / w_abs)
            robot.drive(v, w)
            time.sleep(ctx.dt)
            scan = ctx.scan()
            now = time.monotonic()
            measured, _q, valid = tracker.update(scan, guess_rad=w * (now - last), guess_forward_m=v * (now - last))
            last = now
            if (stall.update(measured) if spin_in_place else stall.update(v, scan)):
                ctx.add_turn(measured)
                return StepResult.failure(Fail.STUCK, "弧線轉向卡住", measured_deg=math.degrees(measured))
    finally:
        robot.stop()
    ctx.add_turn(measured)
    return StepResult.success(f"弧線轉 {math.degrees(measured):+.1f}°（目標 {angle_deg:+.1f}°）",
                              measured_deg=math.degrees(measured), arc=True)


def spin_about_laser(ctx, angle_deg, rate_radps=None):
    """繞 laser 原地轉 angle_deg 度（左正），laser 位置不動（車身繞 laser 轉）。

    遠端轉向是繞右側轉軸 P（laser 右方 0.32 m）轉：只送角速度 ω 時，laser 會被帶著前後移動
    （左轉往後、右轉往前，速度 = −轉軸左右偏移 × ω）。同時送前進速度 v = −pivot_left × ω 剛好抵銷
    → 左轉時邊轉邊前進、右轉時邊轉邊後退，laser 留在原地。
    用途：起點貼牆時轉向（繞 laser 轉一整圈車身都不會碰牆）、任務 1 原地掃描找熊貓。
    閉迴路：LiDAR 掃描比對量轉角；轉角一段時間沒增加 → STUCK。
    """
    mon, robot = ctx.mon, ctx.robot
    pivot_left = float(ctx.geo["turn_pivot_left_m"])
    rate = float(rate_radps or mon.get("spin_rate_radps", 0.25))
    target = math.radians(angle_deg)
    tol = math.radians(float(mon["turn_tol_deg"]))
    min_rate = float(mon["turn_min_rate_radps"])
    scan = ctx.scan()
    tracker = ScanYawTracker(ctx.geo)
    tracker.reset(scan)
    stall = TurnStallDetector(mon)
    measured, last = 0.0, time.monotonic()
    try:
        while abs(target - measured) > tol:
            ctx.check()
            err = target - measured
            w = _sign(err) * min(rate, max(min_rate, 1.5 * abs(err)))
            v = -pivot_left * w
            robot.drive(v, w)
            time.sleep(ctx.dt)
            scan = ctx.scan()
            now = time.monotonic()
            measured, _q, valid = tracker.update(scan, guess_rad=w * (now - last), guess_forward_m=0.0)
            last = now
            if valid and stall.update(measured):
                ctx.add_turn(measured)
                return StepResult.failure(Fail.STUCK, f"繞 laser 轉向卡住（轉了 {math.degrees(measured):.1f}°）",
                                          measured_deg=math.degrees(measured))
    finally:
        robot.stop()
    ctx.add_turn(measured)
    return StepResult.success(f"繞 laser 轉 {math.degrees(measured):+.1f}°（目標 {angle_deg:+.1f}°）",
                              measured_deg=math.degrees(measured))


def turn_until(ctx, predicate, step_deg=30, max_deg=360, direction=1):
    """一邊小步轉一邊檢查 predicate(ctx)（回傳 Detection 或 None），找到就成功；轉滿 max_deg → NOT_FOUND。"""
    turned = 0.0
    while True:
        ctx.check()
        found = predicate(ctx)
        if found:
            return StepResult.success(f"轉了 {turned:.0f}° 找到", detection=found, turned_deg=turned)
        if turned + 1e-6 >= max_deg:
            return StepResult.failure(Fail.NOT_FOUND, f"轉了 {turned:.0f}° 還是沒找到")
        r = turn_by(ctx, direction * step_deg)
        if not r.ok:
            return r
        turned += abs(r.data["measured_deg"])


# ---------------------------------------------------------------- 直行
def drive_distance(ctx, distance_m, speed=None, front_stop_m=None, speed_at=None, low_obstacle=False,
                   rear_stop_m=None):
    """直行 distance_m（負 = 倒車）。有 CollisionGuard 和 StuckDetector 監視。

    speed_at：可選的函式 speed_at(已走距離) -> 速度，用來在途中換速度而不停車
    （例如上坡：衝過台階用快速，過了之後降速）。沒給就全程用 speed。
    low_obstacle：前方確定是矮牆時 True → 防撞用前輪前緣（0.11 m），否則用夾爪（保守）。
    rear_stop_m：倒車時車尾再留多少（預設 monitors.rear_stop_m）；倒回「剛剛待過的位置」時可以放小。
    """
    mon, robot = ctx.mon, ctx.robot
    speed = abs(speed or ctx.cfg["recovery"]["go_home"]["speed_mps"])
    direction = 1 if distance_m >= 0 else -1
    goal = abs(distance_m)
    guard = CollisionGuard(mon, front_stop_m, ctx.geo, low=low_obstacle, rear_stop_m=rear_stop_m)
    stuck = StuckDetector(mon)
    scan = ctx.scan()
    start_xy = ctx.odom_xy(scan)
    start_range = scan.front_distance(10) if direction > 0 else scan.sector_min(170, 190)
    travelled, last = 0.0, time.monotonic()
    try:
        while travelled < goal - 0.01:
            ctx.check()
            hit = guard.check(scan, direction)
            if hit:
                hit.data["travelled_m"] = travelled
                hit.detail += f"（已走 {travelled:.2f} m）"
                return hit
            s = abs(speed_at(travelled)) if speed_at else speed
            v = direction * max(0.05, min(s, 1.5 * (goal - travelled)))     # 快到終點時減速
            robot.drive(v, 0.0)
            time.sleep(ctx.dt)
            scan = ctx.scan()
            now = time.monotonic()
            xy = ctx.odom_xy(scan)
            if xy is not None and start_xy is not None:
                travelled = math.hypot(xy[0] - start_xy[0], xy[1] - start_xy[1])
            else:
                cur = scan.front_distance(10) if direction > 0 else scan.sector_min(170, 190)
                if math.isfinite(cur) and math.isfinite(start_range):
                    travelled = abs(start_range - cur)
                else:                      # 前方沒有東西可量：只能用時間估計（記警告）
                    travelled += abs(v) * (now - last)
            last = now
            if stuck.update(v, scan):
                return StepResult.failure(Fail.STUCK, f"卡住：有送 {v:+.2f} m/s 但位置沒變（已走 {travelled:.2f} m）",
                                          travelled_m=travelled)
    finally:
        robot.stop()
    return StepResult.success(f"走了 {direction * travelled:+.2f} m", travelled_m=travelled)


def line_errors(pose, x0, y0, heading):
    """pose 相對「過 (x0, y0)、方向 heading 的直線」：(沿線前進了多少, 左右偏多少（左正）)。"""
    dx, dy = pose.x - x0, pose.y - y0
    c, s = math.cos(heading), math.sin(heading)
    return dx * c + dy * s, -dx * s + dy * c


def drive_line(ctx, x0, y0, heading, to_along_m, speed=None, speed_at=None, front_stop_m=None,
               max_lateral_m=None, lateral_check=None, log_every_m=0.2, low_obstacle=False,
               no_steer=None, lateral_source=None):
    """沿直線前進，邊走邊修正左右偏差，直到沿線進度 ≥ to_along_m。

    直線：過地圖點 (x0, y0)、方向 heading（rad）。進度、偏差都用 odom 位置算
    （模擬器 odom 位置是實際速度積分，2026-12-04 在橋上量到跟真實位置只差 2 mm）。

    控制（只用比例控制，參數在 monitors.line_*）：
      想要的朝向 = 直線方向 − atan(k_lat × 左右偏差)（偏左就往右切回來，最多切 line_max_cut_deg）
      角速度 = k_head × (想要的朝向 − 目前朝向)，限制在 ±line_max_w_radps
    目前朝向 = 出發時的 ctx.heading + odom yaw 的變化量 + 偏差修正
      （odom yaw 是指令累加；沒有碰撞時跟實際只差 1~3%，修正用的小角度夠準）。
      偏差修正：每走 line_course_m，用 odom 位置算「實際走的方向」（航向），慢慢把估計拉過去。
      不這樣做的話，出發時朝向估計差 2° 就會一直偏 1~2 cm。走完會更新 ctx.heading。

    max_lateral_m：偏差超過這個就立刻停車、回傳 ERROR（例如在橋上，偏太多會掉下去）。
    lateral_check(scan)：可選，回傳「另一種方法量到的左右偏差」或 None，只記在 log 裡對照（例如量側牆）。
    low_obstacle：前方確定是矮牆時 True → 防撞用前輪前緣，否則用夾爪（保守）。
    no_steer=(lo, hi)：沿線進度在這個範圍內不轉向（角速度 0），例如輪子正在撞上坡道台階時。
      這段期間朝向估計照樣用 odom 航向校正。
    lateral_source(scan)：可選，回傳「用感測器直接量到的左右偏差」（例如側牆距離）或 None。
      有值就用它來控制（odom 位置轉向後會累積幾公分誤差，牆是絕對參考）；None 時退回 odom。
      odom 算的偏差一起記在 log 對照。
    """
    mon, robot = ctx.mon, ctx.robot
    speed = abs(speed or ctx.cfg["recovery"]["go_home"]["speed_mps"])
    k_lat = float(mon.get("line_k_lat", 3.0))
    k_head = float(mon.get("line_k_head", 1.5))
    max_cut = math.radians(float(mon.get("line_max_cut_deg", 10.0)))
    max_w = float(mon.get("line_max_w_radps", 0.3))
    guard = CollisionGuard(mon, front_stop_m, ctx.geo, low=low_obstacle)
    stuck = StuckDetector(mon)
    scan = ctx.scan()
    if scan.odom is None:
        return StepResult.failure(Fail.ERROR, "drive_line 需要 odom 位置（實機要改用其他定位）")
    h0, yaw0 = ctx.heading, scan.odom.yaw
    est = h0
    bias = 0.0                                   # 朝向估計的偏差修正（由航向估出來）
    course_m = float(mon.get("line_course_m", 0.1))
    gain = float(mon.get("line_course_gain", 0.3))
    seg = (scan.odom.x, scan.odom.y, 0.0)        # 航向量測的起點 (x, y, 當時的 odom yaw 變化量)
    next_log = None
    along = lateral = 0.0
    w = 0.0
    try:
        while True:
            ctx.check()
            dyaw = wrap_rad(scan.odom.yaw - yaw0)
            moved = math.hypot(scan.odom.x - seg[0], scan.odom.y - seg[1])
            if moved >= course_m:
                # 這一段實際走的方向 vs 這一段的平均朝向估計 → 慢慢修正偏差
                course = math.atan2(scan.odom.y - seg[1], scan.odom.x - seg[0])
                mid = wrap_rad(h0 + bias + (dyaw + seg[2]) / 2)
                bias += gain * wrap_rad(course - mid)
                seg = (scan.odom.x, scan.odom.y, dyaw)
            est = wrap_rad(h0 + bias + dyaw)
            along, lateral = line_errors(scan.odom, x0, y0, heading)
            odom_lateral = lateral
            source = "odom"
            if lateral_source is not None:
                measured = lateral_source(scan)
                if measured is not None:
                    lateral, source = measured, "牆"
            if next_log is None or along >= next_log:
                other = lateral_check(scan) if lateral_check else (odom_lateral if source != "odom" else None)
                ctx.log.info("  沿線 %.2f / %.2f m，左右偏 %+.3f m（%s）%s，朝向誤差 %+.1f°，角速度 %+.2f",
                             along, to_along_m, lateral, source,
                             f"（另一種量法 {other:+.3f}）" if other is not None else "",
                             math.degrees(wrap_rad(est - heading)), w)
                next_log = along + log_every_m
            if max_lateral_m is not None and abs(lateral) > max_lateral_m:
                return StepResult.failure(Fail.ERROR, f"左右偏 {lateral:+.2f} m 超過 ±{max_lateral_m:.2f}，停車",
                                          along_m=along, lateral_m=lateral)
            if along >= to_along_m - 0.01:
                break
            hit = guard.check(scan, 1)
            if hit:
                hit.data.update(along_m=along, lateral_m=lateral)
                return hit
            want = heading - max(-max_cut, min(max_cut, math.atan(k_lat * lateral)))
            w = max(-max_w, min(max_w, k_head * wrap_rad(want - est)))
            if no_steer and no_steer[0] <= along < no_steer[1]:
                w = 0.0
            s = abs(speed_at(along)) if speed_at else speed
            v = max(0.05, min(s, 1.5 * (to_along_m - along)))
            robot.drive(v, w)
            time.sleep(ctx.dt)
            scan = ctx.scan()
            if stuck.update(v, scan):
                return StepResult.failure(Fail.STUCK, f"卡住：有送 {v:+.2f} m/s 但位置沒變（沿線 {along:.2f} m）",
                                          along_m=along, lateral_m=lateral)
    finally:
        robot.stop()
        ctx.heading = est                    # 把邊走邊修的轉角加進朝向估計
    return StepResult.success(f"沿線走到 {along:.2f} m，左右偏 {lateral:+.3f} m", along_m=along, lateral_m=lateral)


def heading_to_face(ctx, pose, x, y, iters=6):
    """要轉到哪個朝向，轉完之後 laser 才會「正對」目標 (x, y)。

    原地轉是繞轉軸 P（不是繞 laser），轉 Δ 之後 laser 會移到 P + R(Δ)(laser − P)，
    所以用幾次固定點迭代求解；目標太近（比轉軸距離還近）時可能無解，回傳最後的近似值。
    """
    pf, pl = float(ctx.geo["turn_pivot_forward_m"]), float(ctx.geo["turn_pivot_left_m"])
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    px, py = pose.x + c * pf - s * pl, pose.y + s * pf + c * pl       # 轉軸的地圖座標
    lx, ly = pose.x - px, pose.y - py                                  # laser 相對轉軸
    theta = math.atan2(y - pose.y, x - pose.x)
    for _ in range(iters):
        d = wrap_rad(theta - pose.yaw)
        cd, sd = math.cos(d), math.sin(d)
        nx, ny = px + cd * lx - sd * ly, py + sd * lx + cd * ly        # 轉完之後的 laser
        theta = math.atan2(y - ny, x - nx)
    return theta


def laser_shift_for_turn(ctx, heading_from, heading_to):
    """原地從 heading_from 轉到 heading_to 之後，laser 在地圖上會移動多少 (dx, dy)。

    轉軸 P = laser + R(h)·p（p = 轉軸在 laser 座標的位置），轉完 laser = P − R(h_to)·p，
    所以位移 = R(h_from)·p − R(h_to)·p。sim 的轉軸在 laser 右方 0.265 m，轉 90° 會移約 0.37 m。
    """
    pf, pl = float(ctx.geo["turn_pivot_forward_m"]), float(ctx.geo["turn_pivot_left_m"])

    def rot(h):
        c, s = math.cos(h), math.sin(h)
        return c * pf - s * pl, s * pf + c * pl

    a, b = rot(heading_from), rot(heading_to)
    return a[0] - b[0], a[1] - b[1]


def point_before_turn(ctx, pose, x, y, heading_to, iters=6):
    """想要「轉到 heading_to 之後 laser 剛好在 (x, y)」：轉之前 laser 要先開到哪裡。

    到達時的朝向 ≈ 從目前位置開過去的方向（go_to_point 是朝目標直線開），
    它又取決於答案本身 → 用固定點迭代。
    """
    px, py = x, y
    for _ in range(iters):
        if math.hypot(px - pose.x, py - pose.y) < 0.05:
            arrive = pose.yaw                                  # 幾乎不用移動：維持目前朝向
        else:
            arrive = math.atan2(py - pose.y, px - pose.x)
        dx, dy = laser_shift_for_turn(ctx, arrive, heading_to)
        px, py = x - dx, y - dy
    return px, py


def go_to_point(ctx, x, y, speed=None, tol_m=0.1, max_legs=4):
    """走到地圖座標 (x, y)（laser 的位置）：先閉迴路轉向目標方向，再直行；最多修正 max_legs 次。

    注意：轉軸不在 laser 上（sim 在右方 0.265 m），原地轉之後 laser 會移動，
    所以轉完一定要「重新計算」距離和方向再走，不能用轉之前算的。
    """
    turn_tol = max(float(ctx.mon["turn_tol_deg"]), 4.0)
    for leg in range(max_legs):
        ctx.check()
        for _ in range(3):                         # 轉向 → 重新計算，直到方向對了
            pose = ctx.pose()
            if pose is None:
                return StepResult.failure(Fail.ERROR, "沒有位置資料（實機沒有 odom），go_to_point 無法使用")
            dx, dy = x - pose.x, y - pose.y
            dist = math.hypot(dx, dy)
            if dist <= tol_m:
                return StepResult.success(f"到達（誤差 {dist:.2f} m）", error_m=dist, legs=leg)
            turn = math.degrees(wrap_rad(math.atan2(dy, dx) - ctx.heading))
            ctx.log.info("go_to_point 第 %d 段：距離 %.2f m，需要轉 %+.1f°", leg + 1, dist, turn)
            if abs(turn) <= turn_tol:
                break
            # 考慮轉軸偏移：算出「轉完後 laser 正對目標」的朝向
            r = turn_to_heading(ctx, heading_to_face(ctx, pose, x, y))   # 原地轉不行會自動改弧線
            if not r.ok:
                return r
        r = drive_distance(ctx, dist, speed)
        if not r.ok:
            return r
    pose = ctx.pose()
    err = math.hypot(x - pose.x, y - pose.y)
    if err <= tol_m * 2:
        return StepResult.success(f"大致到達（誤差 {err:.2f} m）", error_m=err)
    return StepResult.failure(Fail.STUCK, f"修正 {max_legs} 次仍差 {err:.2f} m", error_m=err)


# ---------------------------------------------------------------- 對正 / 接近
def align_to_wall(ctx, center_deg=0.0, half_width_deg=30.0, mode="parallel"):
    """用 LiDAR 擬合牆線對正。mode = parallel（跟牆平行）/ face（正面朝牆）。"""
    scan = ctx.scan()
    ang, linearity, n = wall_angle(scan, center_deg, half_width_deg)
    if ang is None or linearity < 0.9:
        return StepResult.failure(Fail.NOT_FOUND, f"扇形 {center_deg}±{half_width_deg}° 找不到直的牆（點數 {n}）")
    # parallel：牆的方向角就是要轉的角度（轉完後牆跟車頭方向平行）
    # face：車頭要跟牆垂直 → 轉 (牆方向 ∓ 90°)，取轉比較少的那邊
    turn = math.degrees(ang) if mode == "parallel" else math.degrees(ang) - math.copysign(90, ang)
    if abs(turn) <= float(ctx.mon["turn_tol_deg"]):
        return StepResult.success("已經對正", turn_deg=0.0)
    r = turn_by(ctx, turn)
    return r if not r.ok else StepResult.success(f"對正牆線（轉 {turn:+.1f}°）", turn_deg=turn)


def approach(ctx, target_fn, stop_distance_m, speed=None, k_turn=1.2, lost_limit=5):
    """視覺伺服接近目標：target_fn(ctx) → Detection 或 None。目標方向 LiDAR 距離 < stop 就停。"""
    speed = speed or float(ctx.cfg["recovery"]["go_home"]["speed_mps"])
    lost = 0
    try:
        while True:
            ctx.check()
            det = target_fn(ctx)
            if det is None:
                lost += 1
                ctx.robot.stop()
                if lost >= lost_limit:
                    return StepResult.failure(Fail.NOT_FOUND, "接近途中目標不見了")
                continue
            lost = 0
            scan = ctx.scan()
            dist = scan.sector_min(det.bearing_deg - 5, det.bearing_deg + 5)
            if dist <= stop_distance_m:
                return StepResult.success(f"到達目標前 {dist:.2f} m", distance_m=dist, detection=det)
            w = max(-0.5, min(0.5, k_turn * math.radians(det.bearing_deg)))
            v = speed if abs(det.bearing_deg) < 20 else 0.0      # 偏太多先轉正
            ctx.robot.drive(v, w)
            time.sleep(ctx.dt)
    finally:
        ctx.robot.stop()
