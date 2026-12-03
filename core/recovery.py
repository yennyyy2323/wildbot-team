"""共用恢復動作。簽名統一：action(ctx, failure: StepResult) -> StepResult。

回傳成功 = 「可以再試原本的步驟」；失敗 = 換清單裡的下一個恢復動作。
所有轉向都走 motion.turn_by（閉迴路 + 淨空檢查）。
"""

from __future__ import annotations

import math

from . import motion
from .result import Fail, StepResult


def _p(ctx, name):
    return ctx.cfg["recovery"][name]


def rotate_scan(ctx, failure):
    """找不到目標：每次轉 step_deg，轉完用 ctx.memory["detector"](ctx) 檢查，找到就成功。"""
    detect = ctx.memory.get("detector")
    if detect is None:
        return StepResult.failure(Fail.NOT_FOUND, "沒有設定 detector，無法 rotate_scan")
    p = _p(ctx, "rotate_scan")
    r = motion.turn_until(ctx, detect, step_deg=float(p["step_deg"]), max_deg=float(p["max_deg"]))
    if r.ok:
        ctx.memory["last_detection"] = r.data.get("detection")
    return r


def back_off(ctx, failure):
    """倒車一小段（看後方淨空）。"""
    p = _p(ctx, "back_off")
    return motion.drive_distance(ctx, -float(p["distance_m"]), float(p["speed_mps"]))


def realign(ctx, failure):
    """重新對正：優先用任務提供的 ctx.memory["realign_ref"](ctx)；沒有就對正前方最明顯的牆。"""
    ref = ctx.memory.get("realign_ref")
    if ref is not None:
        return ref(ctx)
    p = _p(ctx, "realign")
    return motion.align_to_wall(ctx, 0.0, float(p["sector_deg"]))


def unstuck(ctx, failure):
    """卡住：小倒車 → 往障礙物「反方向」小轉（先檢查淨空），最多 max_attempts 次。"""
    p = _p(ctx, "unstuck")
    last = failure
    for attempt in range(int(p["max_attempts"])):
        r = motion.drive_distance(ctx, -float(p["back_m"]), 0.1)
        scan = ctx.scan()
        left, right = scan.sector_min(20, 90), scan.sector_min(-90, -20)
        turn = float(p["turn_deg"]) * (-1 if left < right else 1)     # 左邊比較近 → 往右轉
        t = motion.turn_by(ctx, turn)
        if t.ok:
            return StepResult.success(f"第 {attempt + 1} 次脫困：倒車後轉 {turn:+.0f}°")
        last = t
    return StepResult.failure(last.reason or Fail.STUCK, f"脫困失敗：{last.detail}")


def wait_and_retry(ctx, failure):
    """停車等一下（感測器抖動、手臂還在晃、斷線重連）。"""
    ctx.robot.stop()
    ctx.sleep(float(_p(ctx, "wait_and_retry")["seconds"]))
    return StepResult.success("等待後重試")


def skip(ctx, failure):
    """放棄這一步：回傳 SKIPPED，狀態機會跳到這一步的 skip_to。"""
    return StepResult.failure(Fail.SKIPPED, f"略過（原因：{failure.short()}）", skip=True)


def go_home(ctx, failure=None):
    """回起點並停成出發時的姿勢：
    1. 走到起點「前方」approach_m 的點（起點後面通常貼牆，車頭先進去夾爪會撞牆）
    2. 轉回出發時的朝向
    3. 倒車進起點（看後方淨空）
    """
    if ctx.home is None:
        return StepResult.failure(Fail.ERROR, "沒有記住起點")
    p = _p(ctx, "go_home")
    d = float(p.get("approach_m", 0.5))
    ax = ctx.home.x + d * math.cos(ctx.home_heading)
    ay = ctx.home.y + d * math.sin(ctx.home_heading)
    r = motion.go_to_point(ctx, ax, ay, float(p["speed_mps"]), float(p["arrive_tol_m"]))
    if not r.ok:
        # 起點旁邊常有牆：車頭朝牆開過去時防撞會提早停。離中繼點夠近就繼續（之後倒車修正）
        pose = ctx.pose()
        near = pose is not None and math.hypot(pose.x - ax, pose.y - ay) <= float(p.get("approach_tol_m", 0.45))
        if not (r.reason == Fail.COLLISION and near):
            return r
        ctx.log.info("go_home：防撞提早停在中繼點附近，繼續轉向與倒車")
    t = motion.turn_to_heading(ctx, ctx.home_heading)
    if not t.ok:
        return t
    pose = ctx.pose()
    back = math.hypot(pose.x - ctx.home.x, pose.y - ctx.home.y)
    b = motion.drive_distance(ctx, -back, float(p["speed_mps"]))
    pose = ctx.pose()
    err = math.hypot(pose.x - ctx.home.x, pose.y - ctx.home.y)
    if not b.ok and err > float(p["arrive_tol_m"]):
        return b
    return StepResult.success(f"回到起點（誤差 {err:.2f} m）", error_m=err)


RECOVERIES = {
    "rotate_scan": rotate_scan,
    "back_off": back_off,
    "realign": realign,
    "unstuck": unstuck,
    "wait_and_retry": wait_and_retry,
    "skip": skip,
    "go_home": go_home,
}
