"""重試模組：依設定檔的 max_tries / timeout_sec / on_fail 執行一個步驟。

on_fail 依「失敗原因」對應不同的恢復動作清單（default 當備用），例如：
    stuck → [unstuck]；collision → [back_off, realign]
"""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field

from config_util import deep_merge
from robot import ArmLimitError, ArmSafetyError, NotConnectedError

from .recovery import RECOVERIES
from .result import Fail, StepResult, StepTimeout, TaskAborted


@dataclass
class RetryPolicy:
    max_tries: int = 3
    timeout_sec: float = 30.0
    backoff_sec: float = 0.5
    on_give_up: str = "abort"
    no_retry: list = field(default_factory=lambda: ["arm_rejected", "disconnected", "aborted"])
    on_fail: dict = field(default_factory=dict)

    def recoveries_for(self, reason):
        key = reason.value if reason else "default"
        return self.on_fail.get(key) or self.on_fail.get("default") or []


def load_policy(cfg, step_key):
    """retry.default 深度合併 retry.steps[step_key]（on_fail 逐個原因合併）。"""
    retry = cfg.get("retry", {})
    merged = deep_merge(retry.get("default", {}), (retry.get("steps") or {}).get(step_key, {}))
    policy = RetryPolicy(**{k: v for k, v in merged.items() if k in RetryPolicy.__dataclass_fields__})
    for name_list in policy.on_fail.values():
        for name in name_list:
            if name not in RECOVERIES:
                raise ValueError(f"{step_key}: 未知的恢復動作 {name}（可用：{list(RECOVERIES)}）")
    if policy.on_give_up not in ("abort", "skip", "go_home"):
        raise ValueError(f"{step_key}: on_give_up 只能是 abort / skip / go_home")
    return policy


def _call(ctx, fn, *args):
    """執行步驟或恢復動作，把例外轉成 StepResult（TaskAborted 例外照樣往外丟）。"""
    try:
        result = fn(ctx, *args)
        if not isinstance(result, StepResult):
            raise TypeError(f"{getattr(fn, '__name__', fn)} 沒有回傳 StepResult")
        return result
    except StepTimeout:
        return StepResult.failure(Fail.TIMEOUT, "超過這一步的時間上限")
    except (ArmLimitError, ArmSafetyError) as error:
        return StepResult.failure(Fail.ARM_REJECTED, str(error))
    except NotConnectedError as error:
        return StepResult.failure(Fail.DISCONNECTED, str(error))
    except (TaskAborted, KeyboardInterrupt):
        raise
    except Exception as error:   # noqa: BLE001 — 程式錯誤也要停車、記錄
        ctx.log.error("步驟發生例外：%s\n%s", error, traceback.format_exc())
        return StepResult.failure(Fail.ERROR, f"{type(error).__name__}: {error}")
    finally:
        try:
            ctx.robot.stop()
        except Exception:   # noqa: BLE001
            pass


def run_step(ctx, step_key, fn, policy=None):
    """執行一個步驟：fn(ctx, attempt) -> StepResult。回傳最後結果；失敗時 data["give_up"] = 放棄策略。"""
    policy = policy or load_policy(ctx.cfg, step_key)
    result = StepResult.failure(Fail.ERROR, "沒有執行")
    for attempt in range(1, policy.max_tries + 1):
        ctx.log.info("▶ %s 第 %d/%d 次（限時 %.0f 秒）", step_key, attempt, policy.max_tries, policy.timeout_sec)
        ctx.start_deadline(policy.timeout_sec)
        start = time.monotonic()
        result = _call(ctx, fn, attempt)
        ctx.clear_deadline()
        ctx.record("step", step_key, result, attempt=attempt, elapsed_s=round(time.monotonic() - start, 2))
        ctx.log.info("  %s %s", step_key, result.short())
        if result.ok:
            return result
        if result.reason and result.reason.value in policy.no_retry:
            ctx.log.warning("  %s 不重試的失敗原因：%s", step_key, result.reason.value)
            break
        if attempt == policy.max_tries:
            break
        for name in policy.recoveries_for(result.reason):
            ctx.log.info("  ↺ 恢復動作：%s", name)
            ctx.start_deadline(policy.timeout_sec)
            rec = _call(ctx, RECOVERIES[name], result)
            ctx.clear_deadline()
            ctx.record("recovery", name, rec, for_step=step_key, attempt=attempt)
            ctx.log.info("    %s %s", name, rec.short())
            if rec.reason == Fail.SKIPPED:
                result = rec
                result.data["give_up"] = "skip"
                return result
            if rec.ok:
                break
        ctx.sleep(policy.backoff_sec)
    result.data["give_up"] = policy.on_give_up
    return result
