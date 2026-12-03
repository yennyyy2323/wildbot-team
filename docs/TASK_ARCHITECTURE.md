# 任務層架構設計（草案，尚未實作）

> 目標：三個任務共用同一套「步驟 → 重試 → 恢復」機制，sim / real 只差設定檔。
> 原則（GOALS.md）：轉向一律閉迴路；每步有超時與重試上限；失敗用共用恢復動作。

## 1. 分層與資料夾

```
team/
├─ robot.py / rosbridge.py / ws_server.py / config_util.py   ← 既有：硬體層（只管收發）
├─ config/
│  ├─ sim.yaml / real.yaml      ← 既有 + 新增 geometry / monitors（物理相關，兩邊不同）
│  └─ tasks.yaml                ← 新增：retry / recovery / 各任務參數（兩邊共用，可被 sim/real 覆蓋）
├─ core/                        ← 新增：任務層共用
│  ├─ result.py      StepResult、Fail（失敗原因）
│  ├─ context.py     TaskContext：robot + 設定 + log + 超時 + 起點記憶 + journal
│  ├─ perception.py  LiDAR / 相機量測：淨空、掃描比對求轉角、牆線角度、Detector 介面
│  ├─ monitors.py    失敗判斷：Timeout、Stuck、Collision、TurnStall、Grasp
│  ├─ motion.py      閉迴路基本動作：turn_by、turn_until、drive_distance、approach、align_to_wall
│  ├─ recovery.py    恢復動作：rotate_scan、back_off、realign、unstuck、wait_and_retry、skip、go_home
│  ├─ retry.py       RetryPolicy、run_step()
│  └─ task_base.py   TaskStateMachine 基底類別、State
├─ tasks/
│  ├─ task2_bridge.py   Task2Bridge(TaskStateMachine)   ← 最先做
│  ├─ task1_panda.py    Task1Panda(TaskStateMachine)
│  └─ task3_door.py     Task3Door(TaskStateMachine)
├─ run_task.py          入口：python run_task.py task2 --backend sim [--ip ...] [--start-state ...]
└─ tests/
   ├─ fake_robot.py     離線假機器人（有牆、轉軸偏移、碰撞會擋住），測重試 / 恢復邏輯不用開 Unity
   └─ test_*.py
```

依賴方向只能往下：`tasks → core → robot`。任務程式不碰 socket、不直接讀 Unity 欄位。

## 2. 結果與失敗原因（core/result.py）

```python
class Fail(str, Enum):
    NOT_FOUND = "not_found"        # 找不到目標（小熊 / 橋 / 門把）
    STUCK = "stuck"                # 有送移動指令，但位置（或轉角）沒變
    COLLISION = "collision"        # LiDAR 行進方向太近
    EMPTY_GRASP = "empty_grasp"    # 夾空：夾爪幾乎完全閉合
    TIMEOUT = "timeout"            # 超過這一步的 timeout_sec
    NO_CLEARANCE = "no_clearance"  # 轉向前檢查：掃過的範圍內有東西
    ARM_REJECTED = "arm_rejected"  # ArmLimitError / ArmSafetyError（不重試，直接上報）
    DISCONNECTED = "disconnected"  # NotConnectedError
    ABORTED = "aborted"            # Ctrl+C / 全任務超時

@dataclass
class StepResult:
    ok: bool
    reason: Fail | None = None
    detail: str = ""
    data: dict = field(default_factory=dict)    # 例如 {"found_bearing_deg": 12.3}
    @staticmethod
    def success(detail="", **data) -> "StepResult"
    @staticmethod
    def failure(reason: Fail, detail="", **data) -> "StepResult"
```

## 3. TaskContext（core/context.py）

```python
class TaskContext:
    robot: Robot; cfg: dict; log: Logger
    home: Pose2D | None            # 起點（odom）＋起點的 LiDAR 掃描（給 go_home 比對）
    home_scan: LidarScan | None
    journal: list[dict]            # 每次嘗試 / 恢復都記一筆 → task_report.json（寫報告用）
    memory: dict                   # 任務自己存的東西，例如上次看到目標的方向
    def start_deadline(self, seconds)   # run_step 設定這一步的期限
    def check(self)                # 每個控制迴圈都要呼叫：超時丟 StepTimeout、Ctrl+C 丟 Aborted
    def scan(self) -> LidarScan    # 取一次 LiDAR（並更新監視器）
    def image(self) -> np.ndarray  # 取一張影像（已套用夾爪遮罩設定）
```

超時是「合作式」的：Python 不能強制中止函式，所以 motion / recovery 的每個迴圈都呼叫 `ctx.check()`；
`run_step` 一定會在結束時 `robot.stop()`。

## 4. 失敗判斷（core/monitors.py）

| 監視器 | 判斷方式 | 產生 |
|---|---|---|
| `TimeoutWatch` | 超過 `timeout_sec` | TIMEOUT |
| `StuckDetector` | 指令線速度 > `min_cmd_mps` 持續 `window_sec`，但 odom **位置** 移動 < `min_move_m`。實機沒 odom → 改看 LiDAR 前 / 後距離是否不變 | STUCK |
| `CollisionGuard` | 行進方向扇形（`sector_deg`）最近距離 < `front_stop_m`（倒車看後方） | COLLISION |
| `TurnStallDetector` | 轉向時「LiDAR 掃描比對的轉角」在 `stall_window_sec` 內增加 < `stall_min_deg`（odom yaw 是指令累加，不能用） | STUCK |
| `GraspChecker` | 闔夾爪後讀實際角度：跟「完全闔起」差 < `empty_tol_deg` → 夾空。實機讀 joint_states；讀不到 → 用相機看夾爪區域有沒有物體 | EMPTY_GRASP |
| （perception） | 搜尋完 `max_deg` 仍沒有偵測到目標 | NOT_FOUND |

```python
class StuckDetector:
    def __init__(self, cfg): ...
    def reset(self)
    def update(self, cmd_linear: float, scan: LidarScan) -> bool   # True = 卡住
class CollisionGuard:
    def check(self, scan: LidarScan, direction: int) -> StepResult | None   # direction +1 前 / -1 後
class TurnStallDetector:
    def update(self, cmd_angular: float, measured_yaw_deg: float) -> bool
class GraspChecker:
    def check(self, arm_result: ArmResult, ctx) -> StepResult
```

## 5. 感知（core/perception.py）— 先定介面，實作隨任務補

```python
def turn_clearance(scan, geo, angle_rad, margin_m) -> tuple[bool, float, float]
    # 車身矩形（geometry.footprint_m）繞轉軸（sim：laser 右方 0.265 m）轉過整個角度，
    # 途中離 LiDAR 點小於 margin_m → 不能原地轉（會改用 arc_turn）。回傳 (可轉, 途中最近距離, margin)
    # ※ 實作時從「圓形半徑」改成「車身矩形」：圓形太保守，起點附近每個方向都不能轉
class ScanYawTracker:          # 閉迴路轉向的「量測」來源
    def reset(self, scan)
    def update(self, scan) -> tuple[float, float]   # (累計轉角 deg, 品質 0~1)；用相鄰兩次掃描的 2D 點雲比對（ICP）
def wall_angle(scan, sector_deg) -> float | None     # realign 用：擬合直線求牆的角度
@dataclass
class Detection: label: str; bearing_deg: float; cx: float; area: float; conf: float; bbox: tuple
class Detector(Protocol):      # 小熊 / 橋 / 門把各一個實作（顏色、輪廓或之後 YOLO）
    def detect(self, image) -> list[Detection]
```

## 6. 閉迴路基本動作（core/motion.py）— 全部回傳 StepResult

```python
def turn_by(ctx, angle_deg, rate=None) -> StepResult
    # 1. turn_clearance 不過 → NO_CLEARANCE
    # 2. 迴圈：drive(0, ±rate) → ScanYawTracker 量轉角 → 剩 < yaw_tol_deg 停；接近時減速
    # 3. odom yaw 只當參考：跟 LiDAR 差 > 門檻 → 記錄「可能被擋住」；TurnStall → STUCK
def turn_until(ctx, predicate, direction=+1, max_deg=360, step_deg=None) -> StepResult
    # 例如「目標在畫面中央」；沒滿足 → NOT_FOUND
def drive_distance(ctx, distance_m, speed=None) -> StepResult
    # sim：odom 位置量距離；real：LiDAR 前 / 後距離變化；Collision / Stuck 監視
def approach(ctx, target_fn, stop_distance_m) -> StepResult
    # 視覺伺服：角速度 ∝ 目標方位，線速度 ∝ (目標方向 LiDAR 距離 - stop)；目標消失 → NOT_FOUND
def align_to_wall(ctx, side, target_angle_deg=0) -> StepResult
```

## 7. 恢復動作（core/recovery.py）

統一簽名：`def action(ctx, failure: StepResult) -> StepResult`；以名稱註冊在 `RECOVERIES` dict。
成功 = 「可以再試原本的步驟」；失敗 = 換清單裡下一個恢復動作。

| 名稱 | 做什麼 | 用在 |
|---|---|---|
| `rotate_scan` | 每次 `step_deg` 閉迴路轉，轉完拍照跑 Detector，找到就成功（存方位到 ctx.memory） | NOT_FOUND |
| `back_off` | 倒車 `distance_m`（看後方淨空） | COLLISION、EMPTY_GRASP、TIMEOUT |
| `realign` | 用任務提供的參考（`ctx.memory["realign_ref"]`，例如橋邊 / 牆）重新對正；沒有就對最近的牆 | COLLISION、EMPTY_GRASP |
| `unstuck` | 停車 → 小倒車 → 往障礙物「反方向」小轉（先檢查淨空）→ 最多 `max_attempts` 次 | STUCK |
| `wait_and_retry` | 停車等 `seconds`（感測器抖動、手臂還在晃、斷線重連） | 預設 |
| `skip` | 回傳特殊結果，狀態機跳到這一步的 `skip_to` | 非必要步驟 |
| `go_home` | 回起點：odom 位置導航 + 與 home_scan 比對修正；任務可覆寫 `route_home()` | 放棄任務時 |

## 8. 重試模組（core/retry.py）

```python
@dataclass
class RetryPolicy:
    max_tries: int
    timeout_sec: float
    backoff_sec: float
    on_fail: dict[str, list[str]]    # 失敗原因 → 恢復動作清單；"default" 當備用
    on_give_up: str                  # 用完次數後：abort / skip / go_home
    no_retry: list[str]              # 這些原因不重試，直接放棄（預設 arm_rejected, disconnected, aborted）

def load_policy(cfg, step_key: str) -> RetryPolicy
    # retry.default 深度合併 retry.steps[step_key]（on_fail 逐個原因合併）

def run_step(ctx, step_key: str, fn: Callable[[TaskContext, int], StepResult],
             policy: RetryPolicy | None = None) -> StepResult:
    for attempt in 1..max_tries:
        ctx.start_deadline(timeout_sec)
        result = fn(ctx, attempt)           # StepTimeout → Fail.TIMEOUT；例外也轉成 StepResult
        robot.stop(); journal 記錄
        if result.ok: return result
        if reason in no_retry: break
        for name in on_fail.get(reason) or on_fail["default"]:
            rec = RECOVERIES[name](ctx, result); journal 記錄
            if rec.ok: break                 # 恢復成功 → 再試
        sleep(backoff_sec)
    return 最後一次失敗（data["give_up"] = on_give_up）
```

## 9. 任務狀態機基底（core/task_base.py）

```python
@dataclass
class State:
    name: str
    run: Callable[[TaskContext, int], StepResult]   # 步驟本身（attempt 從 1 開始）
    next: str                                        # 成功後去哪
    skip_to: str | None = None                       # 放棄策略是 skip 時去哪
    checkpoint: str | None = None                    # 計分點，例如 "grabbed"、"on_bridge"（寫進報告）

class TaskStateMachine:
    name: str = "task"
    initial: str
    def build_states(self) -> list[State]           # 子類別實作
    def route_home(self, ctx) -> StepResult         # 子類別可覆寫（預設用 go_home）
    def on_start(self, ctx) / on_finish(self, ctx, report)   # 可覆寫：記起點、收手臂…
    def run(self, start_state=None) -> TaskReport:
        # 1. 記 home（odom + 掃描）、全任務超時 task_timeout_sec
        # 2. state = initial；while state not in {"DONE", "ABORTED"}:
        #      result = run_step(ctx, f"{self.name}.{state}", s.run)
        #      ok → s.next；失敗 → give_up 決定 abort / skip_to / go_home
        # 3. 任何例外 / Ctrl+C：robot.stop()；存 task_report.json（每步次數、恢復、計分點、耗時）
```

任務只要寫 `build_states()` 和每個步驟函式。以任務 2 為例：
`leave_start → find_bridge → align_ramp → climb → cross → descend → return_home → park → DONE`
（`climb` 的 checkpoint = "on_bridge"、`return_home` 的 checkpoint = "home"）

## 10. 設定檔格式

**config/tasks.yaml（共用；sim.yaml / real.yaml 可用同名區段覆蓋）**
```yaml
task_timeout_sec: 600
retry:
  default:
    max_tries: 3
    timeout_sec: 30
    backoff_sec: 0.5
    on_give_up: abort                 # abort / skip / go_home
    no_retry: [arm_rejected, disconnected, aborted]
    on_fail:
      not_found:    [rotate_scan]
      stuck:        [unstuck]
      collision:    [back_off, realign]
      no_clearance: [back_off]
      empty_grasp:  [back_off, realign]
      timeout:      [back_off]
      default:      [wait_and_retry]
  steps:                              # 只寫跟 default 不同的
    task2.climb:  {max_tries: 2, timeout_sec: 40, on_give_up: go_home, on_fail: {stuck: [back_off, realign]}}
    task1.grasp:  {max_tries: 3, on_fail: {empty_grasp: [back_off, realign]}}
    task1.search: {timeout_sec: 60, on_give_up: go_home}
recovery:
  rotate_scan:    {step_deg: 30, max_deg: 360}
  back_off:       {distance_m: 0.15, speed_mps: 0.1}
  unstuck:        {max_attempts: 2, back_m: 0.10, turn_deg: 20}
  wait_and_retry: {seconds: 1.0}
  go_home:        {speed_mps: 0.2, arrive_tol_m: 0.15}
```

**sim.yaml / real.yaml 新增（物理相關，兩邊不同）**
```yaml
geometry:
  turn_pivot_forward_m: -0.01   # sim：遠端轉向繞模型原點，在 laser 右方 0.265 m（odom 反推）
  turn_pivot_left_m: -0.265
  footprint_m: [0.34, 0.10, 0.20, 0.13]  # 車身 [前, 後, 左, 右]（laser 座標，URDF 推算；⚠ 待 Unity 驗證）
  camera_mask: [0.33, 0.66, 0.67, 1.0]   # 夾爪遮住的區域（比例），偵測時忽略
  # 實際檔案的 monitors 是扁平的 key（例如 stuck_window_sec），以 config/sim.yaml 為準
monitors:
  stuck:     {window_sec: 1.5, min_move_m: 0.02, min_cmd_mps: 0.05}
  collision: {front_stop_m: 0.25, rear_stop_m: 0.25, sector_deg: 30}
  turn:      {rate_radps: 0.4, yaw_tol_deg: 3, clear_margin_m: 0.10, stall_window_sec: 1.0, stall_min_deg: 2}
  grasp:     {close_deg: 175, empty_tol_deg: 3}   # sim 是偏移角、real 是絕對角（≥168），待測
```

## 11. 開放問題（實作前要決定 / 實測）
1. sim 的 `sweep_radius_m`、夾爪「完全闔起」角度要先實測。
2. ScanYawTracker 在空曠處（點太少）品質會變差：品質低時改用 odom yaw，但要同時跑 TurnStall 監視。
3. go_home 在 sim 用 odom 位置；real 沒有 odom，要靠 LiDAR 地標（之後再設計）。
