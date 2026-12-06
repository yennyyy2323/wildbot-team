"""任務狀態機基底類別。三個任務都繼承 TaskStateMachine，只要寫 build_states() 和步驟函式。

    class Task2Bridge(TaskStateMachine):
        name = "task2"
        def build_states(self):
            return [State("leave_start", self.leave_start, next="go_to_ramp"), ...]

執行流程：記住起點 → 從 initial 開始，每個狀態用 run_step()（重試 + 恢復）執行 →
成功走 next；失敗依 on_give_up：abort（結束）/ skip（跳到 skip_to）/ go_home（回起點後結束）。
結束時一定停車，並存 task_report.json（給報告用）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from config_util import load_task_config

from .context import TaskContext
from .recovery import go_home
from .result import StepResult, TaskAborted
from .retry import run_step

DONE, ABORTED = "DONE", "ABORTED"


@dataclass
class State:
    name: str
    run: Callable                     # run(ctx, attempt) -> StepResult
    next: str                         # 成功後的下一個狀態（或 DONE）
    skip_to: str | None = None        # on_give_up = skip 時跳到哪
    checkpoint: str | None = None     # 成功後記錄的計分點（例如 "on_bridge"）


class TaskStateMachine:
    name = "task"

    def __init__(self, robot):
        self.robot = robot
        self.cfg = load_task_config(robot.cfg)
        self.ctx = TaskContext(robot, self.cfg, self.name)
        self.params = self.cfg.get("tasks", {}).get(self.name, {})
        self.states = {s.name: s for s in self.build_states()}
        self.initial = next(iter(self.states))

    # ---------- 子類別實作 ----------
    def build_states(self) -> list:
        raise NotImplementedError

    def on_start(self, ctx):
        """任務開始前（已記住起點）。子類別可覆寫，例如收手臂、設定 detector。"""

    def on_finish(self, ctx, report):
        """任務結束後（已停車）。"""

    def route_home(self, ctx) -> StepResult:
        """放棄任務時怎麼回起點；預設用共用的 go_home。"""
        return go_home(ctx)

    # ---------- 執行 ----------
    def run(self, start_state=None, until=None):
        """執行任務。start_state：從哪個狀態開始（除錯用）；until：執行完這個狀態就停（分段測試用）。"""
        ctx, log = self.ctx, self.ctx.log
        report = {"task": self.name, "start_state": start_state, "until": until, "states": [],
                  "result": None, "checkpoints": {}}
        start = time.monotonic()
        state = start_state or self.initial
        if state not in self.states:
            raise ValueError(f"沒有狀態 {state}；可用：{list(self.states)}")
        try:
            ctx.start_task_timer(float(self.cfg.get("task_timeout_sec", 600)))
            ctx.remember_home()
            self.on_start(ctx)
            while state not in (DONE, ABORTED):
                s = self.states[state]
                log.info("══════ [%s] 狀態：%s ══════", self.name, state)
                result = run_step(ctx, f"{self.name}.{state}", s.run)
                report["states"].append({"state": state, **result.to_dict()})
                if result.ok:
                    if s.checkpoint:
                        ctx.checkpoint(s.checkpoint)
                    if until and state == until:
                        log.info("到達 --until %s，停止", until)
                        state = DONE
                        break
                    # 步驟可以在結果裡指定下一個狀態（例如任務 1 放下熊貓後「再找下一隻」或「結束」）
                    state = result.data.get("next_state", s.next)
                    continue
                give_up = result.data.get("give_up", "abort")
                log.error("狀態 %s 放棄（%s）→ %s", state, result.short(), give_up)
                if give_up == "skip" and s.skip_to:
                    state = s.skip_to
                elif give_up == "go_home":
                    log.info("回起點……")
                    report["go_home"] = self.route_home(ctx).to_dict()
                    state = ABORTED
                else:
                    state = ABORTED
            report["result"] = state
        except (TaskAborted, KeyboardInterrupt) as error:
            log.error("任務中止：%s", error or "Ctrl+C")
            report["result"] = ABORTED
            report["abort_reason"] = str(error) or "KeyboardInterrupt"
        finally:
            self.robot.stop()
            report["elapsed_s"] = round(time.monotonic() - start, 1)
            report["checkpoints"] = ctx.checkpoints
            report["journal"] = ctx.journal
            self.on_finish(ctx, report)
            path = self.robot.save_json("task_report.json", report)
            log.info("任務結果：%s，耗時 %.1f 秒，計分點 %s → %s", report["result"], report["elapsed_s"],
                     list(ctx.checkpoints), path)
        return report
