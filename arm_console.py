"""手臂互動測試：在終端機輸入角度，一邊看 Unity 的 Scene 側面，找出夾得起熊貓的手臂姿勢。

場景：Task1_Panda。執行（在專案根目錄）：
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/arm_console.py
看到 "Waiting for Unity" 後按 Play。程式會先：手臂抬起 → 繞 laser 左轉 90° → 開到藍熊貓前 0.40 m（跟 grasp_probe 一樣）。
然後在「終端機」（不是 Unity）輸入指令，每個手臂指令約 5 秒完成：

    a 20 150 100     → 手臂 axis1=20 axis2=150 gripper=100（三個數字，範圍 −150～150）
    f 0.05           → 往前開 0.05 m（負數 = 倒退）
    t 3              → 原地轉 3°（左正）
    p                → 拍一張相機照片（存到 log 資料夾）
    q                → 結束

所有輸入過的指令和結果都記在 log（arm_console.json），找到能夾起來的組合後把那幾行告訴我。

開門模式（場景 Task2_3_BridgeDoor）：
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/arm_console.py --door
先跑任務 3 的前半段（開到門前 → 顏色找門把 → 轉到壓門把的位置，停在 aim），再讓你輸入指令試壓門把：
    a 57 150 100 → a 57 150 0 → a 65 150 0 → a 73 150 0 → a 85 150 0   （夾爪合起來，從上面一步步往下壓）
    f 0.03 → f 0.03 → f 0.05                                            （壓著門把往前推）
    （2026-12-05 手動成功的順序；手臂停在約 74° = 壓到門把）
找到能把門壓開的組合後告訴我（記在 arm_console.json）。
"""

import argparse
import math

from config_util import load_task_config
from core import motion
from core.context import TaskContext
from robot import Robot

BLUE_PANDA = (1.45, 0.80)


def main():
    parser = argparse.ArgumentParser(description="手臂互動測試")
    parser.add_argument("--config", default="sim")
    parser.add_argument("--dist", type=float, default=0.40, help="laser 停在離熊貓幾公尺")
    parser.add_argument("--no-approach", action="store_true", help="不要開到熊貓前（原地測手臂）")
    parser.add_argument("--wait", type=float, default=None)
    parser.add_argument("--door", action="store_true", help="先跑任務 3 開到門把前（Task2_3_BridgeDoor）")
    args = parser.parse_args()

    with Robot(args.config, run_name="arm_console") as robot:
        log = robot.log
        robot.wait_ready(timeout=args.wait)
        history = []
        if args.door:
            from tasks.task3_door import Task3Door
            task = Task3Door(robot)
            report = task.run(until="aim")
            log.info("任務 3 前半段：%s", report["result"])
            ctx = task.ctx
            ctx.start_task_timer(3600)
        else:
            ctx = TaskContext(robot, load_task_config(robot.cfg), "arm_console")
            ctx.start_task_timer(3600)
            ctx.remember_home()
        if not args.no_approach and not args.door:
            robot.set_arm(axis1=120, axis2=150, gripper=50)
            log.info("轉向：%s", motion.arc_turn(ctx, 90, speed=0.08, laser_radius_m=0.0).short())
            pose = ctx.pose()
            go = math.hypot(BLUE_PANDA[0] - pose.x, BLUE_PANDA[1] - pose.y) - args.dist
            if go > 0.02:
                log.info("前進：%s", motion.drive_distance(ctx, go, 0.1, front_stop_m=0.0, low_obstacle=True).short())
        print("\n=== 可以輸入指令了：a axis1 axis2 gripper ／ f 公尺 ／ t 度 ／ p ／ q ===")
        while True:
            try:
                line = input("> ").strip()
            except EOFError:
                break
            if not line:
                continue
            parts = line.split()
            cmd = parts[0].lower()
            try:
                if cmd == "q":
                    break
                if cmd == "a" and len(parts) == 4:
                    a1, a2, g = (float(v) for v in parts[1:])
                    r = robot.set_arm(axis1=a1, axis2=a2, gripper=g)
                    history.append({"cmd": line, "after": r.after})
                elif cmd == "f" and len(parts) == 2:
                    r = motion.drive_distance(ctx, float(parts[1]), 0.05, front_stop_m=0.0, low_obstacle=True)
                    print("  ", r.short())
                    history.append({"cmd": line, "result": r.short()})
                elif cmd == "t" and len(parts) == 2:
                    r = motion.turn_by(ctx, float(parts[1]), check_clearance=False)
                    print("  ", r.short())
                    history.append({"cmd": line, "result": r.short()})
                elif cmd == "p":
                    robot.get_image()
                    print(f"   照片 #{robot._image_count} 存在 {robot.run_dir / 'images'}")
                    history.append({"cmd": line, "image": robot._image_count})
                else:
                    print("   看不懂。用法：a axis1 axis2 gripper ／ f 公尺 ／ t 度 ／ p ／ q")
            except Exception as error:      # noqa: BLE001 — 互動工具：印錯誤，繼續
                print("   錯誤：", error)
            robot.save_json("arm_console.json", history)
        log.info("結束；紀錄在 %s", robot.run_dir / "arm_console.json")


if __name__ == "__main__":
    main()
