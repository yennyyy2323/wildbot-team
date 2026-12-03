"""步驟結果與失敗原因。每個步驟、動作、恢復動作都回傳 StepResult。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Fail(str, Enum):
    NOT_FOUND = "not_found"          # 找不到目標（小熊 / 橋 / 門把）
    STUCK = "stuck"                  # 有送移動指令，但位置（或轉角）沒變
    COLLISION = "collision"          # LiDAR 行進方向太近
    EMPTY_GRASP = "empty_grasp"      # 夾空：夾爪幾乎完全閉合
    TIMEOUT = "timeout"              # 超過這一步的 timeout_sec
    NO_CLEARANCE = "no_clearance"    # 轉向前檢查：轉動會掃到東西
    ARM_REJECTED = "arm_rejected"    # 手臂安全檢查拒絕（不重試）
    DISCONNECTED = "disconnected"    # 斷線（不重試）
    SKIPPED = "skipped"              # 恢復動作 skip：放棄這一步，狀態機跳到 skip_to
    ABORTED = "aborted"              # Ctrl+C / 全任務超時（不重試）
    ERROR = "error"                  # 程式例外（記錄後當作失敗）


@dataclass
class StepResult:
    ok: bool
    reason: Fail | None = None
    detail: str = ""
    data: dict = field(default_factory=dict)

    @staticmethod
    def success(detail="", **data) -> "StepResult":
        return StepResult(True, None, detail, data)

    @staticmethod
    def failure(reason: Fail, detail="", **data) -> "StepResult":
        return StepResult(False, Fail(reason), detail, data)

    def short(self):
        if self.ok:
            return f"成功 {self.detail}".strip()
        return f"失敗[{self.reason.value}] {self.detail}".strip()

    def to_dict(self):
        return {"ok": self.ok, "reason": self.reason.value if self.reason else None,
                "detail": self.detail, "data": _jsonable(self.data)}


def _jsonable(value):
    """把 data 轉成可以存 JSON 的格式（Pose2D 等物件轉成字串）。"""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return str(value)


class StepTimeout(Exception):
    """ctx.check() 發現這一步超時。"""


class TaskAborted(Exception):
    """全任務超時或使用者中止。"""
