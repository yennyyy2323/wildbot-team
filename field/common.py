"""現場腳本共用：命令列參數、建立 Robot、等使用者按 Enter。

三支腳本（check_real / calibrate / collect_data）都支援：
    --backend sim|real   預設 real（現場用）；sim = Unity 模擬器
    --ip IP              實機 rosbridge 的 IP（覆蓋 config/real.yaml）
    --dry-run            不連線，只印出要送出的訊息（只支援 real）
    --force-arm          讀不到 /joint_states 也允許手臂指令（風險自負）
    --arm-seconds 秒     手臂移動時間 time_from_start（實機，預設 3 秒，比手冊的 1 秒慢，比較安全）
    --no-prompt          不等 Enter，全部自動跑（只建議 dry-run / 模擬器測試用）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

TEAM_DIR = Path(__file__).resolve().parent.parent
if str(TEAM_DIR) not in sys.path:
    sys.path.insert(0, str(TEAM_DIR))     # 讓 field/ 裡的腳本可以 import robot

from robot import Robot  # noqa: E402


def make_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--backend", choices=["sim", "real"], default="real",
                        help="real = 實機（預設），sim = Unity 模擬器")
    parser.add_argument("--ip", default=None, help="實機 rosbridge IP（預設看 config/real.yaml）")
    parser.add_argument("--dry-run", action="store_true", help="不連線，只印出要送出的訊息（只支援 real）")
    parser.add_argument("--force-arm", action="store_true",
                        help="讀不到 /joint_states 也允許手臂指令（風險自負）")
    parser.add_argument("--arm-seconds", type=float, default=3.0,
                        help="實機手臂移動時間 time_from_start（秒，預設 3；手冊範例是 1）")
    parser.add_argument("--no-prompt", action="store_true",
                        help="不等 Enter（只建議 dry-run / 模擬器測試用）")
    parser.add_argument("--wait", type=float, default=None, help="等連線的秒數（預設看設定檔）")
    return parser


def open_robot(args, run_name):
    """依命令列參數建立 Robot。實機會把 --arm-seconds 套到設定。"""
    if args.backend == "sim" and (args.ip or args.dry_run):
        raise SystemExit("--ip / --dry-run 只適用於 --backend real")
    robot = Robot(args.backend, run_name=run_name, ip=args.ip, dry_run=args.dry_run,
                  force_arm=args.force_arm)
    if args.backend == "real":
        if args.arm_seconds <= 0:
            raise SystemExit("--arm-seconds 必須 > 0")
        robot.cfg["arm"]["move_seconds"] = args.arm_seconds
        robot.log.info("手臂移動時間 time_from_start = %.1f 秒（--arm-seconds）", args.arm_seconds)
    robot.log.info("命令列參數：%s", vars(args))
    return robot


class UserQuit(Exception):
    """使用者按 q 結束（或輸入已經結束）。"""


def _input(prompt):
    """input() 的安全版：去掉 BOM（某些終端機 / 管線會加）和空白；
    輸入結束（EOF）視為「結束」，而不是讓程式當掉。"""
    try:
        return input(prompt).replace(chr(0xFEFF), "").strip()
    except EOFError:
        print("\n（沒有更多輸入 → 結束）")
        raise UserQuit() from None


def ask(args, message):
    """印出提示並等 Enter。回傳 'go'（繼續）、'skip'（跳過這一步）；按 q 會丟 UserQuit。"""
    if args.no_prompt:
        print(f"\n>>> {message}  [--no-prompt：自動繼續]")
        return "go"
    while True:
        answer = _input(f"\n>>> {message}\n    [Enter = 繼續 / s = 跳過 / q = 結束] ").lower()
        if answer in ("", "y", "go"):
            return "go"
        if answer in ("s", "skip"):
            return "skip"
        if answer in ("q", "quit", "exit"):
            raise UserQuit()
        print("    請按 Enter、s 或 q")


def ask_yes_no(args, message, default_when_auto=True):
    """問是 / 否問題（y / n）。--no-prompt 時回傳 default_when_auto。"""
    if args.no_prompt:
        print(f"\n>>> {message}  [--no-prompt：自動回答 {'y' if default_when_auto else 'n'}]")
        return default_when_auto
    while True:
        answer = _input(f"\n>>> {message} (y/n) ").lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("    請輸入 y 或 n")


def ask_number(args, message, unit):
    """請使用者輸入量測數值；空白 = 沒量。--no-prompt 時回傳 None。"""
    if args.no_prompt:
        print(f"\n>>> {message}  [--no-prompt：不輸入]")
        return None
    while True:
        text = _input(f"\n>>> {message}（{unit}，沒量就直接按 Enter）：")
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            print("    請輸入數字，例如 9.5 或 -12")


def ask_text(args, message):
    if args.no_prompt:
        return ""
    return _input(f"\n>>> {message}（可空白）：")


def current_arm_pose(robot):
    """手臂「目前角度」[axis1, axis2, gripper]（度）。

    實機：從 /joint_states 讀（讀不到回傳 None）。
    模擬：Unity 沒有 joint_states，回傳設定檔的預設姿勢（模擬器啟動時就在這個姿勢）。
    """
    if robot.backend.name == "real":
        return robot.current_arm_degrees(timeout=2.0)
    default = robot.cfg["arm"]["default"]
    return [float(default["axis1"]), float(default["axis2"]), float(default["gripper"])]
