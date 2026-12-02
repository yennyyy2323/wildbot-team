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


@dataclass
class ArmResult:
    """手臂指令的結果。角度單位：度。"""
    requested: dict                   # 我們要求的偏移 {axis1, axis2, gripper}（已套用安全限制）
    names: list                       # Unity 關節名稱（4 個：axis1, axis2, 左爪, 右爪）
    before: list                      # 指令前實際角度
    target: list                      # Unity 設定的目標角度
    after: list                       # 5 秒後實際角度
    home: list                        # 推算的模型匯入姿勢角度（= target - 偏移）
    elapsed_s: float

    def max_error(self):
        """實際角度與目標的最大差距（度）。"""
        return max(abs(a - t) for a, t in zip(self.after, self.target))


# =====================================================================
# SimBackend：Unity 模擬器（Python 是 WebSocket 伺服器）
# =====================================================================
class SimBackend:
    """負責跟 Unity 的 4 個 Bridge 通訊。只做「傳輸」，座標換算在 Robot 裡。"""

    name = "sim"

    def __init__(self, cfg, log):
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

    def request_image(self):
        return self._request_with_retry("camera", {"op": "request", "topic": "/student/camera/image"},
                                        "/student/camera/image",
                                        float(self.cfg["camera"]["request_timeout_seconds"]))

    def request_scan(self):
        return self._request_with_retry("lidar", {"op": "request", "topic": "/student/lidar/scan"},
                                        "/student/lidar/scan",
                                        float(self.cfg["lidar"]["request_timeout_seconds"]))

    def send_arm(self, axis1, axis2, gripper):
        arm_cfg = self.cfg["arm"]
        # Unity 在處理上一個指令的 5 秒內會丟掉新指令 → 確保間隔足夠
        wait = float(arm_cfg["result_wait_seconds"]) + 0.2 - (time.monotonic() - self._last_arm_send)
        if wait > 0:
            self.log.info("[arm] 等 %.1f 秒讓上一個手臂指令完成", wait)
            time.sleep(wait)
        self._last_arm_send = time.monotonic()
        return self._request("arm", {"op": "request", "topic": "/student/arm/control",
                                     "msg": {"axis1": axis1, "axis2": axis2, "gripper": gripper}},
                             "/student/arm/control_result",
                             float(arm_cfg["result_timeout_seconds"]))


# =====================================================================
# RealBackend：實體機器（rosbridge）— 尚未實作
# =====================================================================
class RealBackend:
    """實體機器用 rosbridge 溝通。介面跟 SimBackend 一樣，Robot 不用改。

    TODO（全部尚未實作，要等拿到實機與手冊）：
      - 連線：rosbridge_url（Python 是「客戶端」，跟模擬相反）
      - 輪子：publish /base_controller/cmd_vel（geometry_msgs/TwistStamped）
              twist.linear.x = linear_mps, twist.angular.z = angular_radps（ROS 本來就是左正）
      - 手臂：publish /arm_controller/joint_trajectory（trajectory_msgs/JointTrajectory）
              角度要從「度」換成 rad，joint_names 對照手冊
      - 相機：subscribe /camera/color/image_raw/compressed（sensor_msgs/CompressedImage）
      - LiDAR：subscribe /scan（sensor_msgs/LaserScan），angle_min/angle_increment 已是左正
      - 回傳格式要跟 SimBackend 一樣（request_image / request_scan / send_arm 的 msg 結構），
        或在 Robot 加一層轉換。
    """

    name = "real"

    def __init__(self, cfg, log):
        self.cfg = cfg
        self.log = log
        log.warning("RealBackend 尚未實作，只能讀設定。topics=%s", cfg.get("topics"))

    def start(self):
        raise NotImplementedError("TODO: 連到實機 rosbridge")

    def wait_ready(self, channels, timeout):
        raise NotImplementedError("TODO")

    def connected(self):
        return {name: False for name in ALL_CHANNELS}

    def set_velocity(self, linear_mps, angular_radps):
        raise NotImplementedError("TODO: publish TwistStamped 到 /base_controller/cmd_vel")

    def set_wheels_raw(self, lf, rf, lr, rr):
        raise NotImplementedError("實機沒有四輪直接控制，請用 set_velocity")

    def stop_wheels(self):
        raise NotImplementedError("TODO: publish 零速 TwistStamped")

    def request_image(self):
        raise NotImplementedError("TODO: subscribe /camera/color/image_raw/compressed")

    def request_scan(self):
        raise NotImplementedError("TODO: subscribe /scan")

    def send_arm(self, axis1, axis2, gripper):
        raise NotImplementedError("TODO: publish JointTrajectory 到 /arm_controller/joint_trajectory")

    def close(self):
        pass


BACKENDS = {"sim": SimBackend, "real": RealBackend}


# =====================================================================
# Robot：給任務程式使用的統一介面
# =====================================================================
class Robot:
    """WildBot 統一介面。

    Robot("sim")                  讀 team/config/sim.yaml
    Robot("real")                 讀 team/config/real.yaml（尚未實作）
    run_name                      log 資料夾名稱，例如 "task1"
    """

    def __init__(self, config="sim", run_name="run"):
        self.cfg = load_config(config)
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
            self.backend = BACKENDS[backend_name](self.cfg, self.log)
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
        self.backend.start()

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
        timeout = float(self.cfg.get("connect_wait_seconds", 300)) if timeout is None else timeout
        self.log.info("等待 Unity 連線 %s（最多 %.0f 秒）→ 現在可以在 Unity 按 Play",
                      list(channels), timeout)
        missing = self.backend.wait_ready(channels, timeout)
        if missing:
            raise NotConnectedError(f"這些通道沒有連上：{missing}。"
                                    "請確認 Unity 在 Play、場景是 Task1_Panda 或 Task2_3_BridgeDoor")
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
        forward, turn = self.backend.set_velocity(lin, ang)
        now = time.monotonic()
        if now - self._last_drive_log > 0.5:      # 避免 log 太多，每 0.5 秒記一次
            self.log.debug("drive linear=%.3f m/s angular=%.3f rad/s → unity forward=%.3f turn=%.3f",
                           lin, ang, forward, turn)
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
    def get_image(self):
        """拍一張照片，回傳 JPEG bytes，並依設定存到 log/images/。"""
        start = time.monotonic()
        msg = self.backend.request_image()
        jpeg = base64.b64decode(msg["data"], validate=True)
        latency = time.monotonic() - start
        if msg.get("format") != "jpeg" or not jpeg.startswith(b"\xff\xd8"):
            raise ValueError("相機回傳的不是 JPEG")
        self._image_count += 1
        self.last_image_size = (msg.get("width"), msg.get("height"))
        log_cfg = self.cfg["log"]
        saved = ""
        if log_cfg.get("save_images", True) and self._image_count % int(log_cfg.get("image_every", 1)) == 0:
            path = self.run_dir / "images" / f"img_{self._image_count:04d}.jpg"
            path.write_bytes(jpeg)
            saved = f" → {path.name}"
        self.log.info("相機 #%d %sx%s %d bytes 耗時 %.3f 秒%s", self._image_count,
                      msg.get("width"), msg.get("height"), len(jpeg), latency, saved)
        return jpeg

    def get_image_array(self):
        """拍一張照片並解碼成 numpy 陣列（OpenCV 的 BGR 格式，shape = (高, 寬, 3)）。"""
        import cv2
        import numpy as np
        jpeg = self.get_image()
        return cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)

    # ---------- LiDAR ----------
    def get_lidar(self):
        """掃描一次，回傳 LidarScan（已轉成左正），並依設定存到 log/scans/。"""
        start = time.monotonic()
        msg = self.backend.request_scan()
        latency = time.monotonic() - start
        scan = self._convert_scan(msg, latency)
        self.last_scan = scan
        log_cfg = self.cfg["log"]
        if log_cfg.get("save_scans", True) and scan.index % int(log_cfg.get("scan_every", 1)) == 0:
            data = scan.to_dict()
            data["raw_unity_msg"] = msg
            self.save_json(f"scans/scan_{scan.index:04d}.json", data)
        dist, ang = scan.nearest()
        self.log.info("LiDAR #%d %d 條射線 命中 %d 前方 %.2f m 最近 %.2f m @ %s° odom %s 耗時 %.3f 秒",
                      scan.index, len(scan.ranges), len(scan.valid_indices()),
                      scan.front_distance(), dist, f"{ang:.0f}" if ang is not None else "-",
                      scan.odom, latency)
        if scan.debug_true_pose is not None:
            self.log.debug("  [debug 真實位置，只供分析] %s", scan.debug_true_pose)
        return scan

    def _convert_scan(self, msg, latency):
        """Unity 原始 LiDAR 訊息 → LidarScan（角度改成左正、位姿改成地圖座標）。"""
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
        self._scan_count += 1
        return LidarScan(stamp=time.time(), index=self._scan_count, ranges=ranges, hits=hits,
                         angles_deg=angles, raw_angles_deg=raw,
                         min_range=float(msg["minRange"]), max_range=float(msg["maxRange"]),
                         odom=odom, debug_true_pose=truth, latency_s=latency)

    def get_odom(self):
        """目前的里程計位姿（Pose2D，地圖座標）。模擬器的 odom 跟著 LiDAR 一起回傳，所以會掃描一次。"""
        return self.get_lidar().odom

    # ---------- 手臂 ----------
    def _clamp_arm(self, name, value):
        low, high = self.cfg["arm"]["limits"][name]
        clamped = max(float(low), min(float(high), float(value)))
        if clamped != value:
            self.log.warning("手臂 %s=%.1f° 超出安全範圍 [%s, %s]，改成 %.1f°",
                             name, value, low, high, clamped)
        return clamped

    def set_arm(self, axis1=None, axis2=None, gripper=None):
        """設定手臂（度，相對於模型匯入姿勢的偏移）。沒給的值用設定檔的 default。

        會卡住約 5 秒等 Unity 回報結果。回傳 ArmResult。
        """
        default = self.cfg["arm"]["default"]
        req = {
            "axis1": self._clamp_arm("axis1", default["axis1"] if axis1 is None else axis1),
            "axis2": self._clamp_arm("axis2", default["axis2"] if axis2 is None else axis2),
            "gripper": self._clamp_arm("gripper", default["gripper"] if gripper is None else gripper),
        }
        self.log.info("手臂指令 axis1=%.1f axis2=%.1f gripper=%.1f（約 5 秒）",
                      req["axis1"], req["axis2"], req["gripper"])
        start = time.monotonic()
        msg = self.backend.send_arm(req["axis1"], req["axis2"], req["gripper"])
        elapsed = time.monotonic() - start
        offsets = [req["axis1"], req["axis2"], req["gripper"], req["gripper"]]
        result = ArmResult(requested=req, names=list(msg["names"]),
                           before=list(msg["beforeDegrees"]), target=list(msg["targetDegrees"]),
                           after=list(msg["afterDegrees"]),
                           home=[t - o for t, o in zip(msg["targetDegrees"], offsets)],
                           elapsed_s=elapsed)
        self._arm_count += 1
        self.save_json(f"arm/arm_{self._arm_count:04d}.json", asdict(result))
        for label, name, b, t, a in zip(("axis1", "axis2", "左爪", "右爪"), result.names,
                                        result.before, result.target, result.after):
            self.log.info("  %s (%s): %.1f → %.1f°（目標 %.1f°，誤差 %.1f°）",
                          label, name, b, a, t, a - t)
        return result

    def arm_home(self):
        """回到設定檔的預設姿勢。"""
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
