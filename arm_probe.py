"""手臂各軸方向測試：每個姿勢拍一張相機畫面，看「哪個軸往哪邊轉、夾爪會不會擋住相機」。

為什麼要測：任務 1 的熊貓很小，近距離（< 0.7 m）時會被夾爪擋在畫面正中間（logs/20261204_215208_collect_panda）。
  需要知道：1) axis1 / axis2 / gripper 正方向是什麼動作（抬起 / 放下、張開 / 夾緊）
            2) 有沒有姿勢可以讓夾爪離開相機畫面（找熊貓、接近時用），夾的時候再放下來

車子不會動，只動手臂（模擬手臂角度是「相對模型匯入姿勢的偏移」，範圍 −150～150，預設 30 / 150 / 50）。
每個指令約 5 秒後 Unity 才回傳角度，全部約 1.5 分鐘。

場景：任一個（Task1_Panda 起點就好）。執行（在專案根目錄）：
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/arm_probe.py
看到 "Waiting for Unity" 後按 Play，可以切到 Display 2（車載相機）或 Scene 視窗看手臂怎麼動。
結果：logs/<時間>_arm_probe/arm_poses.jpg（所有姿勢的相機畫面拼在一起）、arm_probe.json。
"""

import argparse
import time

import cv2
import numpy as np

from robot import Robot

# (說明, axis1, axis2, gripper)：一次只改一個軸，其他用預設 30 / 150 / 50
POSES = [
    ("預設", 30, 150, 50),
    ("axis1 -30", -30, 150, 50),
    ("axis1 0", 0, 150, 50),
    ("axis1 60", 60, 150, 50),
    ("axis1 90", 90, 150, 50),
    ("axis1 120", 120, 150, 50),
    ("axis2 60", 30, 60, 50),
    ("axis2 100", 30, 100, 50),
    ("axis2 130", 30, 130, 50),
    ("gripper 0", 30, 150, 0),
    ("gripper 100", 30, 150, 100),
    ("gripper 150", 30, 150, 150),
    ("預設（回來）", 30, 150, 50),
]


def main():
    parser = argparse.ArgumentParser(description="手臂各軸方向測試（每個姿勢拍照）")
    parser.add_argument("--config", default="sim")
    parser.add_argument("--wait", type=float, default=None)
    args = parser.parse_args()

    with Robot(args.config, run_name="arm_probe") as robot:
        log = robot.log
        robot.wait_ready(timeout=args.wait)
        time.sleep(2.0)                              # Play 剛開始手臂可能還在晃
        tiles, results = [], []
        for name, a1, a2, g in POSES:
            log.info("── 姿勢 %-12s axis1=%4d axis2=%4d gripper=%4d", name, a1, a2, g)
            r = robot.set_arm(axis1=a1, axis2=a2, gripper=g)
            time.sleep(0.5)
            img = robot.get_image_array(quiet=True)
            log.info("   Unity 回傳：%s", r)
            results.append({"name": name, "cmd": [a1, a2, g], "result": str(r), "image": robot._image_count})
            tile = cv2.resize(img, (320, 240))
            cv2.rectangle(tile, (0, 0), (320, 26), (0, 0, 0), -1)
            cv2.putText(tile, f"{a1}/{a2}/{g}", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            tiles.append(tile)
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
        path = robot.run_dir / "arm_poses.jpg"
        cv2.imwrite(str(path), np.vstack(rows))
        robot.save_json("arm_probe.json", results)
        log.info("完成：每個姿勢的相機畫面拼在 %s（順序同 POSES，左上角是 axis1/axis2/gripper）", path)


if __name__ == "__main__":
    main()
