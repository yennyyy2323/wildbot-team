"""rosbridge 客戶端（給 RealBackend 用，只用 Python 標準函式庫，不需要 roslibpy）。

rosbridge 協定就是「WebSocket + JSON」：
    {"op": "advertise", "topic": ..., "type": ...}     宣告我們要發布的 topic
    {"op": "publish",   "topic": ..., "msg": {...}}     發布訊息
    {"op": "subscribe", "topic": ..., "type": ...}      訂閱，之後 rosbridge 會一直送 publish 過來
實機上 rosbridge 是伺服器（預設 port 9090），我們是客戶端，跟模擬器剛好相反。

兩個類別介面相同，RealBackend 不用知道是哪一個：
- RosbridgeClient：真的連線。斷線會自動重連，重連後重新 advertise / subscribe。
- DryRunClient：不連線，把要送出的訊息印出來並存成 jsonl，收資料時回傳假的相機 / LiDAR 資料。
"""

from __future__ import annotations

import json
import math
import select
import threading
import time

from ws_server import WebSocketClosed, ws_connect


def ros_time_now():
    """ROS 2 的時間戳格式 builtin_interfaces/Time：{sec, nanosec}。"""
    now = time.time()
    sec = int(now)
    return {"sec": sec, "nanosec": int((now - sec) * 1e9)}


class _Registry:
    """記錄要 advertise / subscribe 的 topic，重連後要重送一次。"""

    def __init__(self):
        self.advertise = {}     # topic → type
        self.subscribe = {}     # topic → (type, throttle_ms, queue_length)
        self.latest = {}        # topic → (msg, 收到的 monotonic 時間)
        self.counts = {}        # topic → 收到幾則
        self.cond = threading.Condition()


class RosbridgeClient:
    """連到實機 rosbridge（ws://ip:9090）。"""

    def __init__(self, url, log, connect_timeout=3.0, retry_seconds=2.0, on_disconnect=None):
        self.url = url
        self.log = log
        self.connect_timeout = connect_timeout
        self.retry_seconds = retry_seconds
        self.on_disconnect = on_disconnect      # 斷線時呼叫（RealBackend 用來清除速度指令）
        self.reg = _Registry()
        self._conn = None
        self._stop = threading.Event()
        self._connected = threading.Event()
        self.connect_count = 0
        self._thread = threading.Thread(target=self._run, name="rosbridge", daemon=True)

    # ---------- 對外介面 ----------
    def start(self):
        self.log.info("[rosbridge] 連線到 %s（斷線會自動重試）", self.url)
        self._thread.start()

    def is_connected(self):
        return self._connected.is_set()

    def wait_connected(self, timeout):
        return self._connected.wait(timeout)

    def advertise(self, topic, msg_type):
        self.reg.advertise[topic] = msg_type
        self._send_if_connected({"op": "advertise", "id": f"adv:{topic}", "topic": topic, "type": msg_type})

    def subscribe(self, topic, msg_type, throttle_ms=0, queue_length=1):
        self.reg.subscribe[topic] = (msg_type, throttle_ms, queue_length)
        self._send_if_connected(self._subscribe_op(topic))

    def publish(self, topic, msg):
        """發布一則訊息。沒有連線就回傳 False（不會丟例外）。"""
        return self._send_if_connected({"op": "publish", "topic": topic, "msg": msg})

    def wait_message(self, topic, newer_than, timeout):
        """等 topic 收到一則「newer_than（monotonic 時間）之後」的新訊息。逾時丟 TimeoutError。"""
        deadline = time.monotonic() + timeout
        with self.reg.cond:
            while True:
                item = self.reg.latest.get(topic)
                if item is not None and item[1] > newer_than:
                    return item
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    state = "已連線" if self.is_connected() else "未連線"
                    raise TimeoutError(f"[rosbridge] {timeout:.1f} 秒內沒收到 {topic}（{state}，"
                                       f"目前共收到 {self.reg.counts.get(topic, 0)} 則）")
                self.reg.cond.wait(min(remaining, 0.5))

    def message_count(self, topic):
        return self.reg.counts.get(topic, 0)

    def close(self):
        """關閉連線（先 unadvertise）。呼叫前 RealBackend 應該已經送過零速。"""
        self._stop.set()
        conn = self._conn
        if conn is not None and not conn.closed:
            for topic in list(self.reg.advertise):
                try:
                    conn.send_json({"op": "unadvertise", "id": f"adv:{topic}", "topic": topic})
                except OSError:
                    break
            conn.close()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    # ---------- 內部 ----------
    def _subscribe_op(self, topic):
        msg_type, throttle_ms, queue_length = self.reg.subscribe[topic]
        return {"op": "subscribe", "id": f"sub:{topic}", "topic": topic, "type": msg_type,
                "throttle_rate": int(throttle_ms), "queue_length": int(queue_length)}

    def _send_if_connected(self, op):
        conn = self._conn
        if conn is None or conn.closed or not self._connected.is_set():
            return False
        try:
            conn.send_json(op)
            return True
        except OSError as error:
            self.log.error("[rosbridge] 送出失敗：%s", error)
            conn.close()
            return False

    def _run(self):
        """背景執行緒：連線 → 讀訊息；斷線就等一下再重連。"""
        while not self._stop.is_set():
            try:
                conn = ws_connect(self.url, "rosbridge", timeout=self.connect_timeout)
            except (OSError, ValueError, ConnectionError) as error:
                self.log.warning("[rosbridge] 連不上 %s：%s（%.0f 秒後重試）",
                                 self.url, error, self.retry_seconds)
                self._stop.wait(self.retry_seconds)
                continue
            self._conn = conn
            self.connect_count += 1
            try:
                # 重新宣告 / 訂閱（第一次連線或重連都要）
                for topic, msg_type in self.reg.advertise.items():
                    conn.send_json({"op": "advertise", "id": f"adv:{topic}", "topic": topic, "type": msg_type})
                for topic in self.reg.subscribe:
                    conn.send_json(self._subscribe_op(topic))
                self._connected.set()
                self.log.info("[rosbridge] 已連線（第 %d 次）advertise=%s subscribe=%s",
                              self.connect_count, list(self.reg.advertise), list(self.reg.subscribe))
                self._read_loop(conn)
            except (WebSocketClosed, OSError, ValueError, TimeoutError) as error:
                if not self._stop.is_set():
                    self.log.error("[rosbridge] 連線中斷：%s", error)
            finally:
                was_connected = self._connected.is_set()
                self._connected.clear()
                conn.close()
                if was_connected and not self._stop.is_set() and self.on_disconnect:
                    self.on_disconnect()
            self._stop.wait(self.retry_seconds)

    def _read_loop(self, conn):
        while not self._stop.is_set() and not conn.closed:
            # 先用 select 等資料（每 0.5 秒檢查一次要不要結束），
            # 有資料才用較長的 timeout 讀完整則訊息，避免大張影像讀到一半逾時
            readable, _, _ = select.select([conn.sock], [], [], 0.5)
            if not readable:
                continue
            text = conn.recv_text(timeout=10.0)
            try:
                message = json.loads(text)
            except ValueError:
                self.log.warning("[rosbridge] 收到不是 JSON 的訊息：%s", text[:200])
                continue
            op = message.get("op")
            if op == "publish":
                topic = message.get("topic")
                with self.reg.cond:
                    self.reg.latest[topic] = (message.get("msg"), time.monotonic())
                    self.reg.counts[topic] = self.reg.counts.get(topic, 0) + 1
                    self.reg.cond.notify_all()
            elif op == "status":
                # rosbridge 的錯誤回報（例如 topic 型別寫錯）—— 現場除錯很重要，一定要印
                level = message.get("level", "info")
                text = f"[rosbridge status:{level}] {message.get('msg')} (id={message.get('id')})"
                (self.log.error if level == "error" else self.log.warning)(text)
            else:
                self.log.debug("[rosbridge] 收到 op=%s：%s", op, text[:200])


class DryRunClient:
    """--dry-run 用：完全不連線。

    - 送出的每則訊息都寫進 jsonl 檔；終端機只在內容（不含時間戳）改變時才印，避免 20 Hz 洗版。
    - wait_message() 對已訂閱的 topic 回傳 fake_messages[topic]() 產生的假資料。
    """

    def __init__(self, log, record_path, fake_messages=None):
        self.log = log
        self.record_path = record_path
        self.fake_messages = fake_messages or {}
        self.reg = _Registry()
        self._file = open(record_path, "w", encoding="utf-8")
        self._file_lock = threading.Lock()
        self._last_printed = {}     # topic → 上次印出的內容（不含時間戳）
        self._repeat = {}           # topic → 相同內容又送了幾次
        self.publish_counts = {}

    def start(self):
        self.log.info("[dry-run] 不連線；所有要送出的訊息會印出來，並存到 %s", self.record_path)

    def is_connected(self):
        return True

    def wait_connected(self, timeout):
        return True

    def _record(self, op):
        with self._file_lock:
            if not self._file.closed:
                self._file.write(json.dumps({"t": time.time(), **op}, ensure_ascii=False) + "\n")
                self._file.flush()

    def _print(self, op):
        self.log.info("[dry-run 送出] %s", json.dumps(op, ensure_ascii=False, indent=2))

    def advertise(self, topic, msg_type):
        self.reg.advertise[topic] = msg_type
        op = {"op": "advertise", "id": f"adv:{topic}", "topic": topic, "type": msg_type}
        self._record(op)
        self._print(op)

    def subscribe(self, topic, msg_type, throttle_ms=0, queue_length=1):
        self.reg.subscribe[topic] = (msg_type, throttle_ms, queue_length)
        op = {"op": "subscribe", "id": f"sub:{topic}", "topic": topic, "type": msg_type,
              "throttle_rate": int(throttle_ms), "queue_length": int(queue_length)}
        self._record(op)
        self._print(op)

    def publish(self, topic, msg):
        op = {"op": "publish", "topic": topic, "msg": msg}
        self._record(op)
        self.publish_counts[topic] = self.publish_counts.get(topic, 0) + 1
        # 比較時去掉 header.stamp，否則每則都不一樣
        key = json.dumps({k: v for k, v in msg.items() if k != "header"}, sort_keys=True)
        if self._last_printed.get(topic) != key:
            repeated = self._repeat.get(topic, 0)
            if repeated:
                self.log.info("[dry-run] （%s 上一個內容又重複送了 %d 次）", topic, repeated)
            self._print(op)
            self._last_printed[topic] = key
            self._repeat[topic] = 0
        else:
            self._repeat[topic] = self._repeat.get(topic, 0) + 1
        return True

    def wait_message(self, topic, newer_than, timeout):
        if topic not in self.reg.subscribe:
            raise TimeoutError(f"[dry-run] 沒有訂閱 {topic}")
        factory = self.fake_messages.get(topic)
        if factory is None:
            raise TimeoutError(f"[dry-run] {topic} 沒有假資料（實機才會有）")
        time.sleep(0.05)
        self.reg.counts[topic] = self.reg.counts.get(topic, 0) + 1
        return factory(), time.monotonic()

    def message_count(self, topic):
        return self.reg.counts.get(topic, 0)

    def close(self):
        for topic, count in self.publish_counts.items():
            self.log.info("[dry-run] %s 共送出 %d 則", topic, count)
        for topic in list(self.reg.advertise):
            op = {"op": "unadvertise", "id": f"adv:{topic}", "topic": topic}
            self._record(op)
        with self._file_lock:
            self._file.close()


# ---------------- dry-run 假資料 ----------------
def fake_compressed_image():
    """640x480 灰色 JPEG，上面寫 DRY RUN（sensor_msgs/CompressedImage 格式）。"""
    import base64
    import io
    from PIL import Image, ImageDraw
    image = Image.new("RGB", (640, 480), (90, 90, 90))
    ImageDraw.Draw(image).text((270, 230), "DRY RUN", fill=(255, 255, 0))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=75)
    return {"header": {"stamp": ros_time_now(), "frame_id": "camera_color_optical_frame"},
            "format": "jpeg", "data": base64.b64encode(buffer.getvalue()).decode("ascii")}


def fake_laser_scan():
    """360 條射線、四面牆在 2 m 的假 LaserScan（sensor_msgs/LaserScan 格式）。"""
    count = 360
    increment = 2 * math.pi / count
    ranges = []
    for i in range(count):
        a = -math.pi + i * increment
        ranges.append(round(2.0 / max(abs(math.cos(a)), abs(math.sin(a))), 3))
    ranges[10] = None          # rosbridge 會把 inf / NaN 變成 null，假資料也放一個測試
    return {"header": {"stamp": ros_time_now(), "frame_id": "laser"},
            "angle_min": -math.pi, "angle_max": math.pi - increment, "angle_increment": increment,
            "time_increment": 0.0, "scan_time": 0.1, "range_min": 0.12, "range_max": 12.0,
            "ranges": ranges, "intensities": []}
