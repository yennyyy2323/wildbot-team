"""WildBot 共用機器人介面（相機、LiDAR、輪子、手臂）。

任務程式只要 import 這個模組，不要自己開 socket：

    from robot import Robot

    with Robot("sim", run_name="task1") as robot:
        robot.wait_ready()
        image = robot.get_image()          # JPEG bytes（自動存檔）
        scan = robot.get_lidar()           # LidarScan（自動存檔）
        print(scan.front_distance())
        robot.drive_for(0.2, 0.0, 2.0)     # 0.2 m/s 前進 2 秒後停車
        robot.set_arm(axis1=30, axis2=150, gripper=50)

================== 座標與角度慣例（全部集中在這個檔案轉換） ==================
* 角度一律「左邊為正」（逆時針為正，ROS 慣例），單位：介面用 rad 或 deg 會寫清楚。
* 車體座標：x = 前方（夾爪 / 相機那一側），y = 左方。
* 地圖座標（odom、debug 真實位置）：由 Unity 世界座標換算
      map_x = Unity Z,  map_y = -Unity X,  yaw = 逆時針為正
  原點是 Unity 世界原點（不是起點）。可用 Pose2D.relative_to() 換成相對起點。
* drive(linear, angular)：linear 單位 m/s（正 = 前進），angular 單位 rad/s（正 = 左轉）。
  倒車時 angular 的意義不變（正 = 車頭往左轉）。
* LiDAR：angles_deg 中 0° = laser 正前方，+90° = 左邊，-90° = 右邊，±180° = 後方。
  （Unity 原始資料是「右邊為正」，robot.py 已經幫你轉好，原始值留在 raw_angles_deg。）

================== 重要規則 ==================
* LidarScan.debug_true_pose 是 Unity 給的「真實位置」，只能寫 log、做報告誤差分析，
  **不可以用來導航或控制**。導航請用 odom（LidarScan.odom / Robot.get_odom()）。
* drive() 之後如果超過 hold_seconds（預設 1 秒）沒有再呼叫 drive()，會自動停車。
  控制迴圈要持續呼叫 drive()，或用 drive_for()。
* 手臂指令固定要 5 秒才會回傳；這 5 秒內 Unity 會丟掉新指令，所以 set_arm() 會等結果。
* robot.py 佔用 9090~9093 四個 port，執行時不能同時跑老師的 sensor_test 範例。
* 手臂角度超出設定檔 limits 會「拒絕」並丟 ArmLimitError（不會自動修正）。

================== 實機（Robot("real")） ==================
* 透過 rosbridge（ws://<ip>:9090）連 ROS 2；Python 是客戶端。設定在 config/real.yaml。
* Robot("real", dry_run=True)：不連線，只印出 / 存下要送出的訊息（logs/.../dryrun_messages.jsonl），
  相機 / LiDAR 回傳假資料，用來先檢查訊息格式。
* 實機手臂角度是「絕對角度」，跟模擬器的「偏移」不同；實機沒有 odom（get_odom() 回傳 None）。
* 停車：close()、Ctrl+C、程式結束都會送零速；斷線後 drive() 會丟例外。
"""

from __future__ import annotations

import base64
import datetime as _dt
import json
import logging
import math
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from config_util import TEAM_DIR, load_config
from rosbridge import DryRunClient, RosbridgeClient, fake_compressed_image, fake_laser_scan, ros_time_now
from ws_server import WebSocketClosed, WsServer

ALL_CHANNELS = ("wheel", "camera", "lidar", "arm")


# =====================================================================
# 小工具
# =====================================================================
def wrap_deg(angle):
    """把角度換到 (-180, 180]。"""
    angle = (angle + 180.0) % 360.0 - 180.0
    return 180.0 if angle == -180.0 else angle


def wrap_rad(angle):
    """把弧度換到 (-pi, pi]。"""
    return math.atan2(math.sin(angle), math.cos(angle))


def unity_xz_to_map(x, z):
    """Unity 世界座標 (X, Z) → 地圖座標 (x, y)，y 往左為正。"""
    return z, -x


def unity_forward_to_yaw(forward_x, forward_z):
    """Unity 前方向量 (X, Z) → 地圖座標的 yaw（rad，逆時針為正）。"""
    return math.atan2(-forward_x, forward_z)


class NotConnectedError(ConnectionError):
    """在時間內等不到 Unity 連線。"""


# =====================================================================
# 資料結構
# =====================================================================
@dataclass
class Pose2D:
    """平面位姿：x, y（公尺），yaw（rad，逆時針為正）。"""
    x: float
    y: float
    yaw: float

    @property
    def yaw_deg(self):
        return math.degrees(self.yaw)

    def relative_to(self, origin: "Pose2D") -> "Pose2D":
        """把自己換成「以 origin 為原點、origin 的朝向為 x 軸」的座標。"""
        dx, dy = self.x - origin.x, self.y - origin.y
        c, s = math.cos(origin.yaw), math.sin(origin.yaw)
        return Pose2D(c * dx + s * dy, -s * dx + c * dy, wrap_rad(self.yaw - origin.yaw))

    def distance_to(self, other: "Pose2D") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def __str__(self):
        return f"(x={self.x:.3f} m, y={self.y:.3f} m, yaw={self.yaw_deg:.1f}°)"


@dataclass
class LidarScan:
    """一次 LiDAR 掃描（已轉成「左邊為正」）。"""
    stamp: float                      # time.time()
    index: int                        # 這次執行的第幾次掃描
    ranges: list                      # 每條射線距離（公尺）；沒打到 = max_range
    hits: list                        # 每條射線是否真的打到物體
    angles_deg: list                  # 每條射線角度（左正，0 = 前方）
    raw_angles_deg: list              # Unity 原始角度（右正），只供除錯
    min_range: float
    max_range: float
    odom: Pose2D | None = None        # 里程計位姿（laser 的位置），可用於導航
    debug_true_pose: Pose2D | None = field(default=None, repr=False)  # ⚠ 只能 debug！
    latency_s: float = 0.0            # 從要求到收到花了幾秒

    def valid_indices(self):
        return [i for i, (r, h) in enumerate(zip(self.ranges, self.hits))
                if h and math.isfinite(r) and self.min_range <= r <= self.max_range]

    def points(self):
        """打到物體的點，轉成車體座標 [(x 前, y 左), ...]，單位公尺（以 laser 為原點）。"""
        result = []
        for i in self.valid_indices():
            a = math.radians(self.angles_deg[i])
            result.append((self.ranges[i] * math.cos(a), self.ranges[i] * math.sin(a)))
        return result

    def sector_min(self, from_deg, to_deg):
        """角度區間 [from_deg, to_deg]（左正，可跨過 ±180）內最近的距離；沒打到東西回傳 inf。"""
        span = (to_deg - from_deg) % 360.0
        best = math.inf
        for i in self.valid_indices():
            if (self.angles_deg[i] - from_deg) % 360.0 <= span:
                best = min(best, self.ranges[i])
        return best

    def front_distance(self, half_width_deg=10.0):
        """正前方 ±half_width_deg 內最近距離。"""
        return self.sector_min(-half_width_deg, half_width_deg)

    def nearest(self):
        """最近的一點：回傳 (距離, 角度deg)；完全沒打到回傳 (inf, None)。"""
        valid = self.valid_indices()
        if not valid:
            return math.inf, None
        i = min(valid, key=lambda k: self.ranges[k])
        return self.ranges[i], self.angles_deg[i]

    def to_dict(self):
        data = asdict(self)
        data["odom"] = asdict(self.odom) if self.odom else None
        data["debug_true_pose"] = asdict(self.debug_true_pose) if self.debug_true_pose else None
        return data


class ArmLimitError(ValueError):
    """手臂角度超出安全範圍 → 拒絕送出（不會自動修正）。"""


class ArmSafetyError(RuntimeError):
    """手臂安全檢查沒通過（單位沒設定、單位跟 joint_states 不符、讀不到 joint_states）→ 拒絕送出。"""


@dataclass
class ArmResult:
    """手臂指令的結果。角度單位：度。

    模擬：names 有 4 個（axis1, axis2, 左爪, 右爪），角度是「相對模型匯入姿勢的偏移」。
    實機：names 有 3 個（arm_1, arm_2, gripper），角度是絕對角度；
          before / after 要有 joint_states 才有，沒有就是 None。
    """
    requested: dict                   # 我們要求的 {axis1, axis2, gripper}（已通過安全檢查）
    names: list                       # 關節名稱
    before: list | None               # 指令前實際角度
    target: list                      # 目標角度
    after: list | None                # 執行後實際角度
    home: list | None                 # （只有模擬）推算的模型匯入姿勢角度（= target - 偏移）
    elapsed_s: float

    def max_error(self):
        """實際角度與目標的最大差距（度）；沒有實際角度就回傳 None。"""
        if self.after is None:
            return None
        return max(abs(a - t) for a, t in zip(self.after, self.target))


# =====================================================================
# SimBackend：Unity 模擬器（Python 是 WebSocket 伺服器）
# =====================================================================
class SimBackend:
    """負責跟 Unity 的 4 個 Bridge 通訊。只做「傳輸」，座標換算在 Robot 裡。"""

    name = "sim"

    def __init__(self, cfg, log, run_dir=None, dry_run=False, force_arm=False):
        if dry_run:
            raise ValueError("--dry-run 只支援實機（backend real）；模擬器不會對外送訊息，直接用 Unity 測即可")
        self.cfg = cfg
        self.log = log
        host = cfg["host"]
        ports = cfg["ports"]
        drive = cfg["drive"]
        self.full_linear = float(drive["full_linear_speed_mps"])
        self.full_angular = float(drive["full_angular_speed_radps"])
        self.wheel_scale = float(drive["wheel_full_scale"])
        self.send_period = 1.0 / float(drive["send_rate_hz"])
        self.hold_seconds = float(drive["hold_seconds"])
        self.zero_burst = float(drive["zero_burst_seconds"])
        self.reconnect_wait = float(cfg.get("reconnect_wait_seconds", 10))

        self.servers = {
            "wheel": WsServer(host, ports["wheel"], "wheel", log, on_connect=self._on_wheel_connect),
            "camera": WsServer(host, ports["camera"], "camera", log),
            "lidar": WsServer(host, ports["lidar"], "lidar", log),
            "arm": WsServer(host, ports["arm"], "arm", log),
        }
        # 輪速指令狀態（由背景執行緒持續送出）
        self._wheel_lock = threading.Lock()
        self._wheels = [0.0, 0.0, 0.0, 0.0]
        self._wheel_time = 0.0               # 最後一次 drive 的時間
        self._zero_until = 0.0               # 停車後送零速到這個時間
        self._watchdog_logged = False
        self._stop = threading.Event()
        self._wheel_thread = threading.Thread(target=self._wheel_loop, name="wheel-sender", daemon=True)
        self._last_arm_send = 0.0

    # ---------- 生命週期 ----------
    def start(self):
        for server in self.servers.values():
            server.start()
        self._wheel_thread.start()

    def wait_ready(self, channels, timeout):
        deadline = time.monotonic() + timeout
        missing = []
        for name in channels:
            if self.servers[name].wait_connected(max(0.0, deadline - time.monotonic())) is None:
                missing.append(name)
        return missing

    def connected(self):
        return {name: server.current() is not None for name, server in self.servers.items()}

    def close(self):
        self.stop_wheels()
        time.sleep(min(0.3, self.zero_burst))   # 讓零速送出去
        self._stop.set()
        self._wheel_thread.join(timeout=1.0)
        for server in self.servers.values():
            server.stop()

    # ---------- 輪子 ----------
    def _on_wheel_connect(self, conn):
        """輪子連線一建立，Unity 會先送 subscribe 訊息；開一個執行緒把收到的東西讀掉。"""
        def reader():
            while not conn.closed and not self._stop.is_set():
                try:
                    text = conn.recv_text(timeout=3600)
                    self.log.debug("[wheel] Unity 傳來：%s", text[:200])
                except TimeoutError:
                    continue
                except (WebSocketClosed, OSError, ValueError) as error:
                    if not conn.closed:
                        self.servers["wheel"].drop(conn, str(error))
                    return
        threading.Thread(target=reader, name="wheel-reader", daemon=True).start()

    def set_velocity(self, linear_mps, angular_radps):
        """linear: m/s（前正），angular: rad/s（左正）。換算成 Unity 四輪數值。"""
        forward = linear_mps / self.full_linear
        # Unity：turn > 0 = 向右轉；倒車（forward < 0）時轉向會反過來。
        # 我們的 angular > 0 = 左轉（逆時針），所以要加負號，倒車時再乘 -1。
        direction_sign = -1.0 if forward < 0 else 1.0
        turn = -angular_radps / self.full_angular * direction_sign
        forward = max(-1.0, min(1.0, forward))
        turn = max(-1.0, min(1.0, turn))
        # 注意：left/right 不要再 clip，Unity 會用 (left+right)/2、(left-right)/2 還原 forward/turn
        left = (forward + turn) * self.wheel_scale
        right = (forward - turn) * self.wheel_scale
        self.set_wheels_raw(left, right, left, right)
        return forward, turn

    def set_wheels_raw(self, lf, rf, lr, rr):
        with self._wheel_lock:
            self._wheels = [float(lf), float(rf), float(lr), float(rr)]
            self._wheel_time = time.monotonic()
            self._watchdog_logged = False
            if not any(self._wheels):
                self._zero_until = self._wheel_time + self.zero_burst

    def stop_wheels(self):
        self.set_wheels_raw(0, 0, 0, 0)

    def _wheel_loop(self):
        """背景執行緒：以固定頻率送輪速。Unity 0.5 秒沒收到就會停車。"""
        while not self._stop.is_set():
            now = time.monotonic()
            with self._wheel_lock:
                wheels = list(self._wheels)
                moving = any(wheels)
                if moving and now - self._wheel_time > self.hold_seconds:
                    # 看門狗：太久沒有新的 drive() → 停車
                    self._wheels = [0.0, 0.0, 0.0, 0.0]
                    self._zero_until = now + self.zero_burst
                    wheels = list(self._wheels)
                    moving = False
                    if not self._watchdog_logged:
                        self.log.warning("[wheel] 超過 %.1f 秒沒有新的 drive() → 自動停車",
                                         self.hold_seconds)
                        self._watchdog_logged = True
                should_send = moving or now < self._zero_until
            conn = self.servers["wheel"].current()
            if should_send and conn is not None:
                try:
                    conn.send_json({"op": "publish", "topic": "/wheel_speed",
                                    "msg": {"data": wheels}})
                except OSError as error:
                    self.servers["wheel"].drop(conn, str(error))
            self._stop.wait(self.send_period)

    # ---------- request / response 共用 ----------
    def _request(self, channel, payload, expect_topic, timeout):
        server = self.servers[channel]
        with server.request_lock:               # 一次只能有一個 request 在等回覆
            conn = server.wait_connected(self.reconnect_wait)
            if conn is None:
                raise NotConnectedError(f"[{channel}] {self.reconnect_wait:.0f} 秒內等不到 Unity 連線"
                                        "（Unity 有在 Play 嗎？）")
            try:
                dropped = conn.drain()
                if dropped:
                    self.log.debug("[%s] 丟棄 %d 則舊訊息", channel, dropped)
                conn.send_json(payload)
                deadline = time.monotonic() + timeout
                while True:
                    text = conn.recv_text(max(0.01, deadline - time.monotonic()))
                    message = json.loads(text)
                    if message.get("op") == "publish" and message.get("topic") == expect_topic:
                        return message["msg"]
                    self.log.warning("[%s] 收到非預期訊息 topic=%s，忽略",
                                     channel, message.get("topic"))
            except (TimeoutError, WebSocketClosed, OSError, ValueError) as error:
                # 連線狀態不確定 → 直接丟掉這條連線，Unity 會在 3 秒內重連
                server.drop(conn, str(error))
                raise

    def _request_with_retry(self, channel, payload, expect_topic, timeout):
        """相機 / LiDAR 用：斷線或逾時就自動重試一次（重新按 Play 時很常見）。"""
        try:
            return self._request(channel, payload, expect_topic, timeout)
        except (TimeoutError, WebSocketClosed, OSError, ValueError) as error:
            self.log.warning("[%s] 第一次要求失敗（%s），等 Unity 重連後重試一次", channel, error)
            return self._request(channel, payload, expect_topic, timeout)

    # 以下三個函式回傳「統一格式」（跟 RealBackend 一樣），Robot 不用管是模擬還是實機：
    #   request_image() → {"jpeg": bytes, "width", "height", "format"}
    #   request_scan()  → {"ranges", "hits", "angles_deg"(左正), "raw_angles_deg", "min_range",
    #                      "max_range", "odom", "debug_true_pose", "raw"}
    #   send_arm()      → {"names", "before", "target", "after", "home"}（角度：度）
    def request_image(self):
        msg = self._request_with_retry("camera", {"op": "request", "topic": "/student/camera/image"},
                                       "/student/camera/image",
                                       float(self.cfg["camera"]["request_timeout_seconds"]))
        jpeg = base64.b64decode(msg["data"], validate=True)
        if msg.get("format") != "jpeg" or not jpeg.startswith(b"\xff\xd8"):
            raise ValueError("相機回傳的不是 JPEG")
        return {"jpeg": jpeg, "width": msg.get("width"), "height": msg.get("height"),
                "format": msg.get("format")}

    def request_scan(self):
        msg = self._request_with_retry("lidar", {"op": "request", "topic": "/student/lidar/scan"},
                                       "/student/lidar/scan",
                                       float(self.cfg["lidar"]["request_timeout_seconds"]))
        return self._convert_scan(msg)

    @staticmethod
    def _convert_scan(msg):
        """Unity 原始 LiDAR 訊息 → 統一格式（角度改成左正、位姿改成地圖座標）。"""
        ranges = [float(r) for r in msg["ranges"]]
        hits = [bool(h) for h in msg["hits"]]
        if not ranges or len(ranges) != len(hits):
            raise ValueError("LiDAR ranges 和 hits 長度不一致")
        start, step = float(msg["angleStartDegrees"]), float(msg["angleStepDegrees"])
        # Unity：第 i 條 = start + i*step，正值 = 往右（順時針）。我們要左正 → 加負號
        raw = [start + i * step for i in range(len(ranges))]
        angles = [wrap_deg(-a) for a in raw]
        odom = None
        if msg.get("odomAvailable"):
            x, y = unity_xz_to_map(msg["odomX"], msg["odomZ"])
            odom = Pose2D(x, y, unity_forward_to_yaw(msg["odomForwardX"], msg["odomForwardZ"]))
        truth = None
        if "scannerX" in msg:
            x, y = unity_xz_to_map(msg["scannerX"], msg["scannerZ"])
            truth = Pose2D(x, y, unity_forward_to_yaw(msg["scannerForwardX"], msg["scannerForwardZ"]))
        return {"ranges": ranges, "hits": hits, "angles_deg": angles, "raw_angles_deg": raw,
                "min_range": float(msg["minRange"]), "max_range": float(msg["maxRange"]),
                "odom": odom, "debug_true_pose": truth, "raw": msg}

    def send_arm(self, axis1, axis2, gripper):
        arm_cfg = self.cfg["arm"]
        # Unity 在處理上一個指令的 5 秒內會丟掉新指令 → 確保間隔足夠
        wait = float(arm_cfg["result_wait_seconds"]) + 0.2 - (time.monotonic() - self._last_arm_send)
        if wait > 0:
            self.log.info("[arm] 等 %.1f 秒讓上一個手臂指令完成", wait)
            time.sleep(wait)
        self._last_arm_send = time.monotonic()
        msg = self._request("arm", {"op": "request", "topic": "/student/arm/control",
                                    "msg": {"axis1": axis1, "axis2": axis2, "gripper": gripper}},
                            "/student/arm/control_result",
                            float(arm_cfg["result_timeout_seconds"]))
        # Unity 回傳 4 個關節（axis1, axis2, 左爪, 右爪），兩個爪用同一個 gripper 偏移
        offsets = [axis1, axis2, gripper, gripper]
        return {"names": list(msg["names"]), "before": list(msg["beforeDegrees"]),
                "target": list(msg["targetDegrees"]), "after": list(msg["afterDegrees"]),
                "home": [t - o for t, o in zip(msg["targetDegrees"], offsets)]}


# =====================================================================
# RealBackend：實體機器（透過 rosbridge，ROS 2）
# =====================================================================
class RealBackend:
    """實體 WildBot：Python 是 rosbridge 的「客戶端」（跟模擬器相反）。

    ⚠ topic 名稱、訊息型別、角度單位、正負方向都是從手冊整理的，標「待現場確認」，
      全部放在 config/real.yaml，現場改設定檔就好，不用改程式。

    - 輪子：publish TwistStamped 到 cmd_vel（20 Hz 持續送，看門狗 hold_seconds 沒更新就送零速）
    - 手臂：publish JointTrajectory 到 arm topic（角度：度 → 依設定換成 rad）
    - 相機 / LiDAR：subscribe，request_image() / request_scan() 等「下一則新資料」
    - joint_states（可選）：用來讀手臂實際角度
    - 停車保證：close()、程式結束（atexit）、Ctrl+C 都會送零速；
      斷線時會清除速度指令，並讓之後的 drive() 直接丟例外（任務程式中止 → 停車）。
      但斷線當下我們送不出零速，只能靠實機控制器自己的 cmd_vel timeout（待現場問助教）。
    """

    name = "real"

    def __init__(self, cfg, log, run_dir=None, dry_run=False, force_arm=False):
        self.cfg = cfg
        self.log = log
        self.dry_run = dry_run
        self.force_arm = force_arm          # True = 讀不到 joint_states 也允許送手臂指令
        self._arm_checked = False           # 第一個手臂指令前的安全檢查是否已通過
        self.topics = cfg["topics"]
        self.types = cfg["types"]
        rb = cfg["rosbridge"]
        self.url = f"ws://{rb['ip']}:{int(rb['port'])}"
        drive = cfg["drive"]
        self.send_period = 1.0 / float(drive["send_rate_hz"])
        self.hold_seconds = float(drive["hold_seconds"])
        self.zero_burst = float(drive["zero_burst_seconds"])
        self.linear_sign = float(drive.get("linear_sign", 1))
        self.angular_sign = float(drive.get("angular_sign", 1))
        self.frame_id = drive.get("frame_id", "base_link")
        self.stamp_mode = drive.get("stamp_mode", "zero")
        self.use_stamped = self.types["cmd_vel"].endswith("TwistStamped")

        if dry_run:
            record = Path(run_dir or ".") / "dryrun_messages.jsonl"
            self.client = DryRunClient(log, record, fake_messages={
                self.topics["camera"]: fake_compressed_image,
                self.topics["scan"]: fake_laser_scan,
            })
        else:
            self.client = RosbridgeClient(self.url, log,
                                          connect_timeout=float(rb.get("connect_timeout_seconds", 3)),
                                          retry_seconds=float(rb.get("retry_seconds", 2)),
                                          on_disconnect=self._on_disconnect)

        self._wheel_lock = threading.Lock()
        self._cmd = (0.0, 0.0)             # 目前要送的 (linear, angular)，已套用正負號
        self._cmd_time = 0.0
        self._zero_until = 0.0
        self._watchdog_logged = False
        self._stop = threading.Event()
        self._closed = False
        self._wheel_thread = threading.Thread(target=self._wheel_loop, name="cmd_vel-sender", daemon=True)

    # ---------- 生命週期 ----------
    def start(self):
        import atexit
        self.log.info("[real] %s rosbridge=%s", "DRY-RUN（不連線）" if self.dry_run else "實機", self.url)
        self.log.info("[real] ⚠ topic / 型別 / 單位 / 方向皆「待現場確認」：%s", self.topics)
        self.client.start()
        self.client.advertise(self.topics["cmd_vel"], self.types["cmd_vel"])
        self.client.advertise(self.topics["arm"], self.types["arm"])
        self.client.subscribe(self.topics["camera"], self.types["camera"],
                              throttle_ms=int(self.cfg["camera"].get("throttle_ms", 0)), queue_length=1)
        self.client.subscribe(self.topics["scan"], self.types["scan"],
                              throttle_ms=int(self.cfg["lidar"].get("throttle_ms", 0)), queue_length=1)
        if self.topics.get("joint_states"):
            self.client.subscribe(self.topics["joint_states"], self.types["joint_states"],
                                  throttle_ms=100, queue_length=1)
        self._wheel_thread.start()
        atexit.register(self._atexit_stop)     # 程式結束時（含例外）保證送零速

    def wait_ready(self, channels, timeout):
        deadline = time.monotonic() + timeout
        self.log.info("[real] 等待 rosbridge 連線（最多 %.0f 秒）", timeout)
        if not self.client.wait_connected(timeout):
            return list(channels)
        missing = []
        topic_of = {"camera": self.topics["camera"], "lidar": self.topics["scan"]}
        for name in channels:
            if name in topic_of:          # 相機 / LiDAR：要真的收到第一則資料才算好
                try:
                    self.client.wait_message(topic_of[name], -math.inf,
                                             max(0.5, deadline - time.monotonic()))
                except TimeoutError as error:
                    self.log.error("%s", error)
                    missing.append(name)
        return missing

    def connected(self):
        ok = self.client.is_connected()
        return {name: ok for name in ALL_CHANNELS}

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.stop_wheels()
        self._publish_zero_now(repeat=5)   # 不等背景執行緒，直接多送幾次零速
        self._stop.set()
        if self._wheel_thread.is_alive():
            self._wheel_thread.join(timeout=1.0)
        self.client.close()
        try:
            import atexit
            atexit.unregister(self._atexit_stop)
        except Exception:   # noqa: BLE001
            pass

    def _atexit_stop(self):
        if not self._closed:
            self.log.warning("[real] 程式結束但沒有呼叫 close() → 送零速停車")
            self.close()

    def _on_disconnect(self):
        with self._wheel_lock:
            moving = any(self._cmd)
            self._cmd = (0.0, 0.0)
        self.log.error("[real] rosbridge 斷線 → 已清除速度指令%s。之後的 drive() 會丟例外；"
                       "斷線期間實機只能靠控制器的 cmd_vel timeout 停車（待現場確認）",
                       "（斷線前車子在動！）" if moving else "")

    # ---------- 輪子 ----------
    def _stamp(self):
        # zero：時間戳填 0，控制器會用自己的時間（避免筆電和機器人時鐘不同步，指令被當成過期）
        return {"sec": 0, "nanosec": 0} if self.stamp_mode == "zero" else ros_time_now()

    def _twist_msg(self, linear, angular):
        twist = {"linear": {"x": float(linear), "y": 0.0, "z": 0.0},
                 "angular": {"x": 0.0, "y": 0.0, "z": float(angular)}}
        if not self.use_stamped:
            return twist
        return {"header": {"stamp": self._stamp(), "frame_id": self.frame_id}, "twist": twist}

    def set_velocity(self, linear_mps, angular_radps):
        """linear m/s（前正），angular rad/s（左正，ROS 慣例本來就是左正）。"""
        if not self.client.is_connected():
            raise NotConnectedError("rosbridge 沒有連線，拒絕移動（安全起見）")
        cmd = (linear_mps * self.linear_sign, angular_radps * self.angular_sign)
        with self._wheel_lock:
            self._cmd = cmd
            self._cmd_time = time.monotonic()
            self._watchdog_logged = False
            if not any(cmd):
                self._zero_until = self._cmd_time + self.zero_burst
        return cmd

    def set_wheels_raw(self, lf, rf, lr, rr):
        raise NotImplementedError("實機沒有四輪直接控制，請用 drive(linear, angular)")

    def stop_wheels(self):
        with self._wheel_lock:
            self._cmd = (0.0, 0.0)
            self._cmd_time = time.monotonic()
            self._zero_until = self._cmd_time + self.zero_burst

    def _publish_zero_now(self, repeat=1):
        for _ in range(repeat):
            self.client.publish(self.topics["cmd_vel"], self._twist_msg(0.0, 0.0))
            time.sleep(0.05)

    def _wheel_loop(self):
        """背景執行緒：固定頻率送 cmd_vel；看門狗：hold_seconds 沒有新的 drive() 就停車。"""
        while not self._stop.is_set():
            now = time.monotonic()
            with self._wheel_lock:
                cmd = self._cmd
                moving = any(cmd)
                if moving and now - self._cmd_time > self.hold_seconds:
                    self._cmd = cmd = (0.0, 0.0)
                    self._zero_until = now + self.zero_burst
                    moving = False
                    if not self._watchdog_logged:
                        self.log.warning("[real] 超過 %.1f 秒沒有新的 drive() → 自動停車", self.hold_seconds)
                        self._watchdog_logged = True
                should_send = moving or now < self._zero_until
            if should_send:
                self.client.publish(self.topics["cmd_vel"], self._twist_msg(*cmd))
            self._stop.wait(self.send_period)

    # ---------- 相機 ----------
    def request_image(self):
        topic = self.topics["camera"]
        msg, _ = self.client.wait_message(topic, time.monotonic(),
                                          float(self.cfg["camera"]["request_timeout_seconds"]))
        data = msg.get("data")
        # rosbridge 會把 uint8[] 編成 base64 字串；少數版本會給數字陣列，兩種都處理
        jpeg = base64.b64decode(data) if isinstance(data, str) else bytes(data or [])
        fmt = str(msg.get("format", ""))
        if not jpeg.startswith(b"\xff\xd8"):
            raise ValueError(f"相機影像不是 JPEG（format={fmt!r}，開頭 {jpeg[:4]!r}）— 待現場確認壓縮格式")
        width = height = None
        try:
            import io
            from PIL import Image
            width, height = Image.open(io.BytesIO(jpeg)).size   # 只讀檔頭，很快
        except Exception:   # noqa: BLE001
            pass
        return {"jpeg": jpeg, "width": width, "height": height, "format": fmt}

    # ---------- LiDAR ----------
    def request_scan(self):
        lidar = self.cfg["lidar"]
        msg, _ = self.client.wait_message(self.topics["scan"], time.monotonic(),
                                          float(lidar["request_timeout_seconds"]))
        rmin, rmax = float(msg["range_min"]), float(msg["range_max"])
        amin, inc = float(msg["angle_min"]), float(msg["angle_increment"])
        offset = float(lidar.get("angle_offset_deg", 0.0))      # 待現場確認：0° 是否朝夾爪方向
        reverse = bool(lidar.get("reverse", False))              # 待現場確認：是否左正
        ranges, hits, angles, raw_angles = [], [], [], []
        for i, r in enumerate(msg["ranges"]):
            raw = math.degrees(amin + i * inc)                  # ROS LaserScan 本來就是左正（逆時針）
            angle = -raw if reverse else raw
            raw_angles.append(raw)
            angles.append(wrap_deg(angle + offset))
            # rosbridge 把 inf / NaN 變成 null
            valid = r is not None and math.isfinite(float(r)) and rmin <= float(r) <= rmax
            hits.append(valid)
            ranges.append(float(r) if valid else rmax)
        return {"ranges": ranges, "hits": hits, "angles_deg": angles, "raw_angles_deg": raw_angles,
                "min_range": rmin, "max_range": rmax, "odom": None, "debug_true_pose": None, "raw": msg}

    # ---------- 手臂 ----------
    # 安全設計（角度單位設錯可能燒壞夾爪，例如控制器吃度、我們卻送 rad：168° → 2.93）：
    #   1. real.yaml 的 arm.command_unit 沒有預設值，必須明確寫 deg 或 rad，否則拒絕任何手臂指令。
    #   2. 第一個手臂指令送出前，先讀 /joint_states 印出目前角度，檢查數值大小跟 command_unit 是否相符。
    #   3. 讀不到 /joint_states → 拒絕，除非 Robot(force_arm=True)（腳本的 --force-arm）。
    def _command_unit(self):
        """回傳 'deg' 或 'rad'；沒有明確設定就丟 ArmSafetyError。"""
        unit = self.cfg["arm"].get("command_unit")
        unit = str(unit).strip().lower() if unit is not None else ""
        if unit not in ("deg", "rad"):
            raise ArmSafetyError(
                f"config/real.yaml 的 arm.command_unit 是 {self.cfg['arm'].get('command_unit')!r}，"
                "必須明確設定為 deg 或 rad（請先看手冊的範例指令確認單位）。"
                "單位設錯時，例如控制器吃度、我們送 rad，168° 會變成 2.93°，可能燒壞夾爪 → 拒絕送出手臂指令")
        return unit

    def read_joint_states_raw(self, newer_than=None, timeout=1.0):
        """讀 joint_states 原始值：回傳 {joint_name: 原始數值}（只包含設定檔的三個 joint）；
        沒有設定 topic、逾時、或缺少某個 joint 就回傳 None。"""
        topic = self.topics.get("joint_states")
        if not topic:
            return None
        try:
            msg, _ = self.client.wait_message(topic, -math.inf if newer_than is None else newer_than, timeout)
        except TimeoutError:
            return None
        names = list(msg.get("name", []))
        positions = list(msg.get("position", []))
        result = {}
        for joint in self.cfg["arm"]["joint_names"]:
            if joint not in names or names.index(joint) >= len(positions):
                self.log.warning("[real] joint_states 裡沒有 %s（收到的 name=%s）", joint, names)
                return None
            result[joint] = float(positions[names.index(joint)])
        return result

    def _joint_degrees(self, newer_than=None, timeout=0.0):
        """joint_states 換成度 [arm_1, arm_2, gripper]；讀不到或單位沒設定就回傳 None。"""
        raw = self.read_joint_states_raw(newer_than, timeout)
        if raw is None:
            return None
        try:
            unit = self._command_unit()
        except ArmSafetyError:
            return None
        values = list(raw.values())
        return [math.degrees(v) for v in values] if unit == "rad" else values

    def current_arm_degrees(self, timeout=1.0):
        """目前手臂角度（度）[arm_1, arm_2, gripper]；需要 joint_states 和 command_unit，沒有就回傳 None。"""
        return self._joint_degrees(newer_than=time.monotonic(), timeout=timeout)

    def check_arm_safety(self):
        """第一個手臂指令前的安全檢查（通過一次之後就不再檢查）。不通過丟 ArmSafetyError。"""
        if self._arm_checked:
            return
        unit = self._command_unit()
        raw = self.read_joint_states_raw(newer_than=time.monotonic(), timeout=2.0)
        if raw is None:
            reason = ("joint_states topic 沒有設定" if not self.topics.get("joint_states")
                      else f"2 秒內讀不到 {self.topics['joint_states']}（或缺少 joint {self.cfg['arm']['joint_names']}）")
            if not self.force_arm:
                raise ArmSafetyError(f"{reason}，無法確認目前手臂角度和單位 → 拒絕手臂指令。"
                                     "確定要送的話請加 --force-arm（風險自負）")
            self.log.warning("[real] ⚠ %s，但有 --force-arm → 不檢查單位，直接送手臂指令", reason)
            self._arm_checked = True
            return
        self.log.info("[real] 目前 joint_states 原始值：%s", {k: round(v, 4) for k, v in raw.items()})
        limits = self.cfg["arm"]["limits"]
        for (joint, value), key in zip(raw.items(), ("axis1", "axis2", "gripper")):
            deg = math.degrees(value) if unit == "rad" else value
            low, high = (float(v) for v in limits[key])
            note = "" if low <= deg <= high else f"  ⚠ 不在安全範圍 [{low:g}, {high:g}] 內"
            self.log.info("[real]   %s = %.4f（%s）= %.1f°%s", joint, value, unit, deg, note)
        values = [abs(v) for v in raw.values()]
        two_pi = 2 * math.pi
        if unit == "deg" and all(v <= two_pi for v in values):
            raise ArmSafetyError(
                f"command_unit=deg，但 joint_states 讀到的值都 ≤ 2π（{[round(v, 3) for v in raw.values()]}），"
                "看起來是 rad → 單位可能設錯，拒絕手臂指令")
        if unit == "rad" and any(v > two_pi + 0.5 for v in values):
            raise ArmSafetyError(
                f"command_unit=rad，但 joint_states 讀到 > 2π 的值（{[round(v, 3) for v in raw.values()]}），"
                "看起來是度 → 單位可能設錯，拒絕手臂指令")
        self.log.info("[real] 手臂單位檢查通過（command_unit=%s）", unit)
        self._arm_checked = True

    def send_arm(self, axis1, axis2, gripper):
        arm = self.cfg["arm"]
        degrees = [float(axis1), float(axis2), float(gripper)]
        self.check_arm_safety()                       # 單位 / joint_states 檢查，不通過就丟例外
        unit = self._command_unit()
        positions = [math.radians(d) if unit == "rad" else d for d in degrees]
        move = float(arm.get("move_seconds", 1.0))   # 手冊第 26 頁範例：time_from_start 1 秒
        sec = int(move)
        msg = {
            # stamp = 0 → 控制器收到就立刻開始執行（避免時鐘不同步）
            "header": {"stamp": {"sec": 0, "nanosec": 0}, "frame_id": ""},
            "joint_names": list(arm["joint_names"]),
            "points": [{"positions": positions, "velocities": [], "accelerations": [], "effort": [],
                        "time_from_start": {"sec": sec, "nanosec": int((move - sec) * 1e9)}}],
        }
        before = self._joint_degrees()
        sent_at = time.monotonic()
        if not self.client.publish(self.topics["arm"], msg):
            raise NotConnectedError("rosbridge 沒有連線，手臂指令沒有送出")
        time.sleep(move + float(arm.get("settle_seconds", 0.5)))
        after = self._joint_degrees(newer_than=sent_at, timeout=1.0)
        if self.topics.get("joint_states") and after is None and not self.dry_run:
            self.log.warning("[real] 沒收到 joint_states，無法確認手臂實際角度")
        return {"names": list(arm["joint_names"]), "before": before, "target": degrees,
                "after": after, "home": None}


BACKENDS = {"sim": SimBackend, "real": RealBackend}


# =====================================================================
# Robot：給任務程式使用的統一介面
# =====================================================================
class Robot:
    """WildBot 統一介面。

    Robot("sim")                  讀 team/config/sim.yaml
    Robot("real")                 讀 team/config/real.yaml（實機，透過 rosbridge）
    run_name                      log 資料夾名稱，例如 "task1"
    ip                            （實機）覆蓋設定檔的 rosbridge ip
    dry_run                       （實機）不連線，只印出要送出的訊息
    force_arm                     （實機）讀不到 joint_states 時仍允許手臂指令（風險自負）
    """

    def __init__(self, config="sim", run_name="run", ip=None, dry_run=False, force_arm=False):
        self.cfg = load_config(config)
        if ip:
            if "rosbridge" not in self.cfg:
                raise ValueError("--ip 只適用於實機（backend real）")
            self.cfg["rosbridge"]["ip"] = ip
        self.dry_run = dry_run
        if dry_run:
            run_name = f"{run_name}_dryrun"
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_cfg = self.cfg["log"]
        self.run_dir = (TEAM_DIR / log_cfg["dir"] / f"{stamp}_{run_name}").resolve()
        (self.run_dir / "images").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "scans").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "arm").mkdir(parents=True, exist_ok=True)
        self.log = self._setup_logger(f"wildbot.{stamp}_{run_name}", log_cfg.get("level", "INFO"))
        self.log.info("Log 資料夾：%s", self.run_dir)
        self.log.info("設定檔：%s", self.cfg["_config_path"])

        backend_name = self.cfg.get("backend", "sim")
        try:
            self.backend = BACKENDS[backend_name](self.cfg, self.log, run_dir=self.run_dir, dry_run=dry_run,
                                                    force_arm=force_arm)
        except Exception:
            self.log.exception("無法建立 %s backend", backend_name)
            for handler in list(self.log.handlers):
                handler.close()
                self.log.removeHandler(handler)
            raise
        self._image_count = 0
        self._scan_count = 0
        self._arm_count = 0
        self.last_scan: LidarScan | None = None
        self.last_image_size = None
        self._lin_limit = float(self.cfg["drive"]["max_linear_mps"])
        self._ang_limit = float(self.cfg["drive"]["max_angular_radps"])
        self._last_drive_log = 0.0
        try:
            self.backend.start()
        except Exception:
            self.close()
            raise

    # ---------- log ----------
    def _setup_logger(self, name, level):
        logger = logging.getLogger(name)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        fmt = logging.Formatter("%(asctime)s.%(msecs)03d %(levelname)-7s %(message)s", "%H:%M:%S")
        file_handler = logging.FileHandler(self.run_dir / "run.log", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)          # 檔案裡全部都記
        file_handler.setFormatter(fmt)
        console = logging.StreamHandler()
        console.setLevel(getattr(logging, str(level).upper(), logging.INFO))
        console.setFormatter(fmt)
        logger.addHandler(file_handler)
        logger.addHandler(console)
        return logger

    def save_json(self, filename, data):
        """任務程式也可以用這個把資料存到這次的 log 資料夾。"""
        path = self.run_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path

    # ---------- 連線 ----------
    def wait_ready(self, channels=ALL_CHANNELS, timeout=None):
        """等 Unity 連上指定的通道。看到「等待 Unity 連線」後請按 Play。"""
        is_real = self.backend.name == "real"
        if timeout is None:
            source = self.cfg.get("rosbridge", {}) if is_real else self.cfg
            timeout = float(source.get("connect_wait_seconds", 300))
        if is_real:
            self.log.info("等待實機 rosbridge 與資料 %s（最多 %.0f 秒）", list(channels), timeout)
        else:
            self.log.info("等待 Unity 連線 %s（最多 %.0f 秒）→ 現在可以在 Unity 按 Play",
                          list(channels), timeout)
        missing = self.backend.wait_ready(channels, timeout)
        if missing:
            hint = ("請確認機器人 IP、rosbridge 有啟動（00_start_all.sh）、topic 名稱正確" if is_real
                    else "請確認 Unity 在 Play、場景是 Task1_Panda 或 Task2_3_BridgeDoor")
            raise NotConnectedError(f"這些通道沒有連上：{missing}。{hint}")
        self.log.info("全部通道已連線：%s", list(channels))

    def connected(self):
        return self.backend.connected()

    # ---------- 輪子 ----------
    def drive(self, linear, angular=0.0):
        """設定速度：linear m/s（前正），angular rad/s（左正）。

        持續有效到下一次 drive()/stop()；超過 hold_seconds 沒更新會自動停車。
        """
        lin = max(-self._lin_limit, min(self._lin_limit, float(linear)))
        ang = max(-self._ang_limit, min(self._ang_limit, float(angular)))
        if (lin, ang) != (linear, angular):
            self.log.warning("drive(%.3f, %.3f) 超過安全上限，改成 (%.3f, %.3f)",
                             linear, angular, lin, ang)
        sent = self.backend.set_velocity(lin, ang)
        now = time.monotonic()
        if now - self._last_drive_log > 0.5:      # 避免 log 太多，每 0.5 秒記一次
            # sim：sent = Unity (forward, turn)；real：sent = 送出的 (linear.x, angular.z)
            self.log.debug("drive linear=%.3f m/s angular=%.3f rad/s → %s 指令 (%.3f, %.3f)",
                           lin, ang, self.backend.name, *sent)
            self._last_drive_log = now

    def drive_for(self, linear, angular, seconds):
        """以指定速度移動 seconds 秒，然後停車（會卡住直到完成）。"""
        self.log.info("drive_for linear=%.3f m/s angular=%.3f rad/s %.2f 秒", linear, angular, seconds)
        end = time.monotonic() + seconds
        try:
            while time.monotonic() < end:
                self.drive(linear, angular)
                time.sleep(min(0.1, max(0.0, end - time.monotonic())))
        finally:
            self.stop()

    def stop(self):
        self.backend.stop_wheels()
        self.log.debug("stop")

    def drive_wheels(self, lf, rf, lr, rr):
        """直接指定 Unity 四輪數值（±500 = 全速），只建議除錯用。"""
        self.log.info("drive_wheels %s", [lf, rf, lr, rr])
        self.backend.set_wheels_raw(lf, rf, lr, rr)

    # ---------- 相機 ----------
    def get_image(self, quiet=False):
        """拍一張照片，回傳 JPEG bytes，並依設定存到 log/images/。quiet=True：終端機不印。"""
        start = time.monotonic()
        msg = self.backend.request_image()        # 統一格式 {"jpeg", "width", "height", "format"}
        jpeg = msg["jpeg"]
        latency = time.monotonic() - start
        self._image_count += 1
        self.last_image_size = (msg.get("width"), msg.get("height"))
        log_cfg = self.cfg["log"]
        saved = ""
        if log_cfg.get("save_images", True) and self._image_count % int(log_cfg.get("image_every", 1)) == 0:
            path = self.run_dir / "images" / f"img_{self._image_count:04d}.jpg"
            path.write_bytes(jpeg)
            saved = f" → {path.name}"
        (self.log.debug if quiet else self.log.info)("相機 #%d %sx%s %d bytes 耗時 %.3f 秒%s", self._image_count,
                      msg.get("width"), msg.get("height"), len(jpeg), latency, saved)
        return jpeg

    def get_image_array(self, quiet=False):
        """拍一張照片並解碼成 numpy 陣列（OpenCV 的 BGR 格式，shape = (高, 寬, 3)）。"""
        import cv2
        import numpy as np
        jpeg = self.get_image(quiet=quiet)
        return cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)

    # ---------- LiDAR ----------
    def get_lidar(self, quiet=False):
        """掃描一次，回傳 LidarScan（已轉成左正），並依設定存到 log/scans/。

        quiet=True：終端機不印（只寫進 run.log），給 10 Hz 的控制迴圈用。"""
        start = time.monotonic()
        data = self.backend.request_scan()        # 統一格式，已轉成左正
        latency = time.monotonic() - start
        self._scan_count += 1
        scan = LidarScan(stamp=time.time(), index=self._scan_count, ranges=data["ranges"],
                         hits=data["hits"], angles_deg=data["angles_deg"],
                         raw_angles_deg=data["raw_angles_deg"], min_range=data["min_range"],
                         max_range=data["max_range"], odom=data["odom"],
                         debug_true_pose=data["debug_true_pose"], latency_s=latency)
        self.last_scan = scan
        log_cfg = self.cfg["log"]
        if log_cfg.get("save_scans", True) and scan.index % int(log_cfg.get("scan_every", 1)) == 0:
            saved = scan.to_dict()
            saved["raw_msg"] = data["raw"]        # 原始訊息（Unity 或 ROS LaserScan）
            self.save_json(f"scans/scan_{scan.index:04d}.json", saved)
        dist, ang = scan.nearest()
        (self.log.debug if quiet else self.log.info)("LiDAR #%d %d 條射線 命中 %d 前方 %.2f m 最近 %.2f m @ %s° odom %s 耗時 %.3f 秒",
                      scan.index, len(scan.ranges), len(scan.valid_indices()),
                      scan.front_distance(), dist, f"{ang:.0f}" if ang is not None else "-",
                      scan.odom, latency)
        if scan.debug_true_pose is not None:
            self.log.debug("  [debug 真實位置，只供分析] %s", scan.debug_true_pose)
        return scan

    def get_odom(self):
        """目前的里程計位姿（Pose2D，地圖座標）。模擬器的 odom 跟著 LiDAR 一起回傳，所以會掃描一次。
        實機目前沒有接 odom topic，會回傳 None。"""
        return self.get_lidar().odom

    # ---------- 手臂 ----------
    def _check_arm(self, name, value):
        """安全檢查：超出範圍就丟 ArmLimitError，整個指令都不送（不會自動修正）。"""
        low, high = (float(v) for v in self.cfg["arm"]["limits"][name])
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = math.nan
        if not math.isfinite(value) or not low <= value <= high:
            self.log.error("拒絕手臂指令：%s=%s° 超出安全範圍 [%g, %g]°", name, value, low, high)
            raise ArmLimitError(f"手臂 {name}={value}° 超出安全範圍 [{low:g}, {high:g}]°，指令沒有送出")
        return value

    def arm_limits(self):
        """目前設定檔的安全範圍 {axis1: (low, high), ...}（度）。"""
        return {k: (float(v[0]), float(v[1])) for k, v in self.cfg["arm"]["limits"].items()}

    def current_arm_degrees(self, timeout=1.0):
        """（實機）從 joint_states 讀目前手臂角度 [axis1, axis2, gripper]；模擬或讀不到回傳 None。"""
        reader = getattr(self.backend, "current_arm_degrees", None)
        return reader(timeout) if reader else None

    def read_joint_states_raw(self, timeout=2.0):
        """（實機）joint_states 的原始數值 {joint: 值}，不做單位換算；模擬或讀不到回傳 None。"""
        reader = getattr(self.backend, "read_joint_states_raw", None)
        return reader(newer_than=time.monotonic(), timeout=timeout) if reader else None

    def set_arm(self, axis1=None, axis2=None, gripper=None):
        """設定手臂角度（度）。沒給的值用設定檔的 default（實機沒有 default 時一定要三個都給）。

        模擬：相對於模型匯入姿勢的偏移，卡住約 5 秒等 Unity 回報結果。
        實機：絕對角度，送出後等 move_seconds + settle_seconds。
        三個值都會先做安全檢查，任一個超出範圍就丟 ArmLimitError，什麼都不送。回傳 ArmResult。
        """
        default = self.cfg["arm"].get("default") or {}
        given = {"axis1": axis1, "axis2": axis2, "gripper": gripper}
        req = {}
        for name, value in given.items():
            if value is None:
                if default.get(name) is None:
                    raise ArmLimitError(f"手臂 {name} 沒有給值，設定檔也沒有 default（實機請三個都指定）")
                value = default[name]
            req[name] = self._check_arm(name, value)
        self.log.info("手臂指令 axis1=%.1f axis2=%.1f gripper=%.1f", req["axis1"], req["axis2"], req["gripper"])
        start = time.monotonic()
        try:
            msg = self.backend.send_arm(req["axis1"], req["axis2"], req["gripper"])
        except ArmSafetyError as error:
            self.log.error("拒絕手臂指令（安全檢查）：%s", error)
            raise
        elapsed = time.monotonic() - start
        result = ArmResult(requested=req, names=list(msg["names"]), before=msg["before"],
                           target=list(msg["target"]), after=msg["after"], home=msg["home"],
                           elapsed_s=elapsed)
        self._arm_count += 1
        self.save_json(f"arm/arm_{self._arm_count:04d}.json", asdict(result))
        labels = ("axis1", "axis2", "左爪", "右爪") if len(result.names) == 4 else ("axis1", "axis2", "gripper")
        for i, (label, name) in enumerate(zip(labels, result.names)):
            t = result.target[i]
            b = result.before[i] if result.before else None
            a = result.after[i] if result.after else None
            fmt = lambda v: "?" if v is None else f"{v:.1f}"   # noqa: E731
            self.log.info("  %s (%s): %s → %s°（目標 %.1f°，誤差 %s°）", label, name, fmt(b), fmt(a), t,
                          fmt(None if a is None else a - t))
        return result

    def arm_home(self):
        """回到設定檔的預設姿勢（實機要先在 real.yaml 填 default）。"""
        return self.set_arm()

    # ---------- 結束 ----------
    def close(self):
        self.log.info("關閉 Robot（先停車）")
        try:
            self.backend.close()
        finally:
            for handler in list(self.log.handlers):
                handler.close()
                self.log.removeHandler(handler)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self.log.error("程式發生錯誤：%s: %s", exc_type.__name__, exc)
        self.close()
        return False
