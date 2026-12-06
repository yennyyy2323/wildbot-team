"""任務入口。

執行（在專案根目錄；看到「現在可以在 Unity 按 Play」再按 Play）：
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/run_task.py task2
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/run_task.py task2 --until leave_start
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/run_task.py task2 --start-state face_ramp

結果：logs/<時間>_task2/task_report.json（每個狀態、重試、恢復動作、計分點）＋ run.log。
"""

from __future__ import annotations

import argparse
import sys

from robot import Robot
from tasks.task1_panda import Task1Panda
from tasks.task1_survey import Task1Survey
from tasks.task2_bridge import Task2Bridge
from tasks.task3_door import Task3Door

TASKS = {"task1": Task1Panda, "survey": Task1Survey, "task2": Task2Bridge, "task3": Task3Door}


def main():
    parser = argparse.ArgumentParser(description="執行任務（全自主）")
    parser.add_argument("task", choices=sorted(TASKS))
    parser.add_argument("--backend", choices=["sim", "real"], default="sim")
    parser.add_argument("--ip", default=None, help="實機 rosbridge IP")
    parser.add_argument("--start-state", default=None, help="從哪個狀態開始（除錯用）")
    parser.add_argument("--until", default=None, help="做完這個狀態就停（分段測試用）")
    parser.add_argument("--wait", type=float, default=None, help="等連線秒數")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="臨時改任務參數（tasks.<任務>.KEY），例如 --set max_pandas=2")
    args = parser.parse_args()

    with Robot(args.backend, run_name=args.task, ip=args.ip) as robot:
        robot.wait_ready(timeout=args.wait)
        # 不再固定等 1 秒：狀態機開始時 ctx.remember_home() 會等到 LiDAR 就緒、車子停穩才記住起點
        task = TASKS[args.task](robot)
        for item in args.set:
            import yaml
            key, _, value = item.partition("=")
            task.params[key.strip()] = yaml.safe_load(value)
            robot.log.info("臨時參數：%s = %r", key.strip(), task.params[key.strip()])
        report = task.run(start_state=args.start_state, until=args.until)
    print(f"\n結果：{report['result']}　計分點：{list(report['checkpoints'])}　耗時 {report['elapsed_s']} 秒")
    sys.exit(0 if report["result"] == "DONE" else 1)


if __name__ == "__main__":
    main()
