"""極簡 WebSocket 伺服器（只用 Python 標準函式庫）。

為什麼要自己寫：Unity 的 Bridge 是 WebSocket「客戶端」，會主動連到
ws://127.0.0.1:9090~9093，所以 Python 這邊要當「伺服器」。
老師的範例每支腳本都自己寫一份，這裡整理成一個共用模組給 robot.py 用。

重點設計：
- WsServer 會在背景「一直」接受新連線。Unity 停止 Play 再重新 Play 時，
  會建立新連線，我們就用新的取代舊的，不需要重開 Python。
  （如果不一直接受，Unity 的主執行緒會卡在連線握手上。）
- WsConnection 包一條連線，負責收發 WebSocket 文字訊息。
- ws_connect() 是「客戶端」版本，給實機 rosbridge 用（實機上 rosbridge 是伺服器）。
"""

import base64
import hashlib
import json
import logging
import os
import select
import socket
import struct
import threading
import time

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"   # WebSocket 規格固定字串
MAX_MESSAGE_BYTES = 20_000_000                    # 單則訊息上限 20 MB（相機 JPEG 約 70 KB）


class WebSocketClosed(ConnectionError):
    """對方（Unity）關閉了連線。"""


def _recv_exact(sock, count):
    """從 socket 讀剛好 count 個位元組。"""
    data = bytearray()
    while len(data) < count:
        chunk = sock.recv(count - len(data))
        if not chunk:
            raise WebSocketClosed("連線被對方中斷（Unity 停止 Play 或 rosbridge 關閉）")
        data.extend(chunk)
    return bytes(data)


def _unmask(data, mask):
    """客戶端（Unity）送來的資料有 4 bytes 的 XOR mask，要還原。
    用大整數一次 XOR，比逐 byte 迴圈快很多（相機影像約 90 KB）。"""
    if not data:
        return data
    length = len(data)
    key = (mask * (length // 4 + 1))[:length]
    return (int.from_bytes(data, "big") ^ int.from_bytes(key, "big")).to_bytes(length, "big")


def _server_handshake(sock, timeout=5.0):
    """完成 WebSocket 握手（HTTP 101 Switching Protocols）。"""
    sock.settimeout(timeout)
    data = bytearray()
    while b"\r\n\r\n" not in data:
        chunk = sock.recv(4096)
        if not chunk:
            raise WebSocketClosed("握手時 Unity 斷線")
        data.extend(chunk)
        if len(data) > 16384:
            raise ValueError("握手資料太大")
    key = None
    for line in data.decode("latin1").split("\r\n"):
        if line.lower().startswith("sec-websocket-key:"):
            key = line.split(":", 1)[1].strip()
    if not key:
        raise ValueError("Unity 沒有送 Sec-WebSocket-Key")
    accept = base64.b64encode(hashlib.sha1((key + GUID).encode("ascii")).digest()).decode("ascii")
    sock.sendall(("HTTP/1.1 101 Switching Protocols\r\n"
                  "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                  f"Sec-WebSocket-Accept: {accept}\r\n\r\n").encode("ascii"))


def ws_connect(url, name, timeout=3.0):
    """當「客戶端」連到 ws://host:port/path（實機的 rosbridge 用），回傳 WsConnection。

    跟模擬器相反：實機上 rosbridge 是伺服器，我們主動連過去。
    """
    if not url.startswith("ws://"):
        raise ValueError(f"只支援 ws:// 網址：{url}")
    rest = url[len("ws://"):]
    hostport, _, path = rest.partition("/")
    host, _, port = hostport.partition(":")
    port = int(port or 80)
    path = "/" + path
    sock = socket.create_connection((host, port), timeout=timeout)
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        sock.sendall((f"GET {path} HTTP/1.1\r\nHost: {hostport}\r\n"
                      "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                      f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode("ascii"))
        # 一次讀 1 byte 直到標頭結束，避免把握手後的 WebSocket 資料也讀走
        data = bytearray()
        while not data.endswith(b"\r\n\r\n"):
            chunk = sock.recv(1)
            if not chunk:
                raise WebSocketClosed(f"{name}: 握手時伺服器斷線")
            data.extend(chunk)
            if len(data) > 16384:
                raise ValueError(f"{name}: 握手回應太大")
        lines = data.decode("latin1").split("\r\n")
        if " 101 " not in lines[0] + " ":
            raise ConnectionError(f"{name}: 伺服器拒絕 WebSocket 握手：{lines[0]}")
        expected = base64.b64encode(hashlib.sha1((key + GUID).encode("ascii")).digest()).decode("ascii")
        accept = next((l.split(":", 1)[1].strip() for l in lines
                       if l.lower().startswith("sec-websocket-accept:")), None)
        if accept != expected:
            raise ConnectionError(f"{name}: Sec-WebSocket-Accept 不正確")
    except BaseException:
        sock.close()
        raise
    return WsConnection(sock, (host, port), name, client=True)


class WsConnection:
    """一條已經握手完成的 WebSocket 連線（伺服器端）。"""

    def __init__(self, sock, peer, name, client=False):
        self.sock = sock
        self.peer = peer
        self.name = name
        self.client = client                 # True = 我們是客戶端（連實機 rosbridge），送出要加 mask
        self.closed = False
        self.connected_at = time.monotonic()
        self._send_lock = threading.Lock()   # 避免兩個執行緒同時送資料把封包弄亂

    # ---------- 送出 ----------
    def _send_frame(self, opcode, payload):
        length = len(payload)
        mask_bit = 0x80 if self.client else 0x00
        if length < 126:
            header = bytes((0x80 | opcode, mask_bit | length))
        elif length < 65536:
            header = bytes((0x80 | opcode, mask_bit | 126)) + struct.pack("!H", length)
        else:
            header = bytes((0x80 | opcode, mask_bit | 127)) + struct.pack("!Q", length)
        if self.client:
            # WebSocket 規定：客戶端送出的資料一定要用隨機 4 bytes mask 做 XOR
            mask = os.urandom(4)
            header += mask
            payload = _unmask(payload, mask)      # XOR 是對稱的，加 mask 跟解 mask 同一個函式
        with self._send_lock:
            self.sock.sendall(header + payload)   # 伺服器送出的資料不需要 mask

    def send_json(self, obj):
        self._send_frame(0x1, json.dumps(obj, separators=(",", ":")).encode("utf-8"))

    # ---------- 接收 ----------
    def recv_text(self, timeout):
        """收一則完整的文字訊息，最多等 timeout 秒。會自動回應 ping、處理 close。"""
        deadline = time.monotonic() + timeout
        message = bytearray()
        receiving = False
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{self.name}: 等待回應逾時")
            self.sock.settimeout(remaining)
            first, second = _recv_exact(self.sock, 2)
            final = bool(first & 0x80)
            opcode = first & 0x0F
            length = second & 0x7F
            if length == 126:
                length = struct.unpack("!H", _recv_exact(self.sock, 2))[0]
            elif length == 127:
                length = struct.unpack("!Q", _recv_exact(self.sock, 8))[0]
            if len(message) + length > MAX_MESSAGE_BYTES:
                raise ValueError(f"{self.name}: 訊息超過 {MAX_MESSAGE_BYTES} bytes")
            mask = _recv_exact(self.sock, 4) if second & 0x80 else None
            data = _recv_exact(self.sock, length)
            if mask:
                data = _unmask(data, mask)
            if opcode == 0x8:          # close
                self.close()
                raise WebSocketClosed(f"{self.name}: 對方關閉連線（Unity 停止 Play 或 rosbridge 關閉）")
            if opcode == 0x9:          # ping → 回 pong
                self._send_frame(0xA, data)
                continue
            if opcode == 0xA:          # pong → 忽略
                continue
            if opcode == 0x1:          # 文字訊息開頭
                receiving = True
            elif opcode != 0x0 or not receiving:
                raise ValueError(f"{self.name}: 不預期的 WebSocket opcode {opcode}")
            message.extend(data)
            if final:
                return message.decode("utf-8")

    def has_pending(self):
        """socket 裡是不是還有沒讀的資料（不會卡住）。"""
        if self.closed:
            return False
        readable, _, _ = select.select([self.sock], [], [], 0)
        return bool(readable)

    def drain(self):
        """把殘留的舊訊息讀掉丟棄，回傳丟掉幾則。用在送出新 request 之前。"""
        count = 0
        while self.has_pending():
            self.recv_text(timeout=2.0)
            count += 1
        return count

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.sock.close()
        except OSError:
            pass


class WsServer:
    """在一個 port 上一直等 Unity 連線；新連線會取代舊連線。"""

    def __init__(self, host, port, name, logger, on_connect=None):
        self.host = host
        self.port = port
        self.name = name
        self.log = logger
        self.on_connect = on_connect          # 新連線建立時呼叫 on_connect(conn)
        self.request_lock = threading.Lock()  # 一次只允許一個 request 在等回覆
        self.connect_count = 0
        self._conn = None
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self._listener.bind((host, port))
        except OSError as error:
            self._listener.close()
            raise OSError(f"{name}: 無法使用 port {port}，可能有其他程式（例如老師的範例腳本）"
                          f"正在使用。請先關掉它。原始錯誤：{error}") from error
        self._listener.listen(2)
        self._listener.settimeout(0.5)
        self._thread = threading.Thread(target=self._accept_loop, name=f"ws-{name}", daemon=True)

    def start(self):
        self._thread.start()
        self.log.info("[%s] 等待 Unity 連線 ws://%s:%d", self.name, self.host, self.port)

    def _accept_loop(self):
        while not self._stop.is_set():
            try:
                sock, peer = self._listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                _server_handshake(sock)
            except (OSError, ValueError) as error:
                self.log.warning("[%s] 握手失敗：%s", self.name, error)
                sock.close()
                continue
            conn = WsConnection(sock, peer, self.name)
            with self._cond:
                old = self._conn
                self._conn = conn
                self.connect_count += 1
                self._cond.notify_all()
            if old is not None:
                old.close()
                self.log.info("[%s] Unity 重新連線（第 %d 次），舊連線已關閉",
                              self.name, self.connect_count)
            else:
                self.log.info("[%s] Unity 已連線", self.name)
            if self.on_connect:
                try:
                    self.on_connect(conn)
                except Exception:   # noqa: BLE001 — callback 出錯不能讓 accept 迴圈停掉
                    self.log.exception("[%s] on_connect 發生錯誤", self.name)

    def current(self):
        """目前可用的連線；沒有就回傳 None。"""
        with self._cond:
            if self._conn is not None and self._conn.closed:
                self._conn = None
            return self._conn

    def wait_connected(self, timeout):
        """等到有連線為止，最多 timeout 秒。回傳連線或 None。"""
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._conn is None or self._conn.closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self._stop.is_set():
                    return None
                self._cond.wait(min(remaining, 0.5))
            return self._conn

    def drop(self, conn, reason=""):
        """這條連線壞了：關掉它，等 Unity 自動重連（約 3 秒內）。"""
        conn.close()
        with self._cond:
            if self._conn is conn:
                self._conn = None
        self.log.warning("[%s] 連線中斷%s；等待 Unity 自動重連",
                         self.name, f"（{reason}）" if reason else "")

    def stop(self):
        self._stop.set()
        try:
            self._listener.close()
        except OSError:
            pass
        with self._cond:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
            self._cond.notify_all()
