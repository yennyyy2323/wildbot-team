# 實體 WildBot 現場檢查清單

> 實機只能在現場使用，時間有限。照順序做，打勾後再往下。
> 標「待確認」的事項要在現場確認，結果寫回 `config/real.yaml` 和 `CLAUDE.md`。
> 下面的指令都在 **專案根目錄**（`PhysicalAI_final_project`）的 PowerShell 執行。

---

## 0. 出發前（在家完成）

- [ ] **親自核對手冊第 24～26 頁**，跟 `config/real.yaml` 逐項比對：
  - [ ] 第 24 頁角度限制：arm_1 30～210°、arm_2 0～240°、gripper 168～240°（240 全開，168 接近闔起，**小於 168 會燒掉**）
  - [ ] 第 25 頁格式：`positions` 單位是 rad → `arm.command_unit: rad`
  - [ ] 第 26 頁範例：`positions: [1.0, 1.0, 3.0]`、`time_from_start: {sec: 1}` → 換算 57°/57°/172°，在限制內
  - [ ] joint 名稱（`arm_1_joint`、`arm_2_joint`、`gripper_joint`）、topic 名稱、訊息型別
- [ ] 更新程式：`cd wildbot_workspace/team; git pull; cd ../..`
- [ ] 用 dry-run 跑三支腳本，確認沒有錯誤、訊息格式正確：
  ```powershell
  .\.venv\Scripts\python.exe wildbot_workspace/team/field/check_real.py --dry-run --force-arm --no-prompt
  ```
  ```powershell
  .\.venv\Scripts\python.exe wildbot_workspace/team/field/calibrate.py --dry-run --force-arm --no-prompt
  ```
  ```powershell
  .\.venv\Scripts\python.exe wildbot_workspace/team/field/collect_data.py --dry-run --duration 3
  ```
  送出的訊息存在 `wildbot_workspace/team/logs/<時間>_*_dryrun/dryrun_messages.jsonl`。
- [ ] 要帶的東西：筆電 + 充電器、（如果需要）網路線 / USB 網卡、捲尺、量角器、紙膠帶、手機（拍照）、手冊。
- [ ] 分工：一人操作筆電，一人顧車（隨時準備按 Ctrl+C 或扶住車子），一人量測 / 拍照 / 記錄。

---

## 1. 連線到機器人

- [ ] 筆電連上機器人網路（WiFi 名稱 / 密碼：問助教，**不要寫進 git**）
- [ ] 確認機器人 IP，並測試連線：`ping <機器人IP>`
- [ ] SSH 登入機器人（帳號 `wildbot`，密碼：待助教公布，**不要寫進 git**）：
  ```powershell
  ssh wildbot@<機器人IP>
  ```
  （也可以用 VS Code 的 Remote - SSH 擴充連線，同一組帳號）
- [ ] 啟動 Docker（**指令以手冊 / 助教說明為準**，以下為參考）：
  ```bash
  docker ps -a                        # 看有哪些 container、是否已在執行
  docker start <container名稱>        # 沒在執行的話啟動
  docker exec -it <container名稱> bash
  ```
- [ ] 在 container 裡執行啟動腳本：
  ```bash
  ./00_start_all.sh
  ```
  記下它印出的訊息（拍照）。確認 rosbridge 有啟動（通常是 port 9090）。

---

## 2. 用 Foxglove 確認 topic

- [ ] 打開 Foxglove 桌面版 → Open connection → 選 **Rosbridge** → 輸入 `ws://<機器人IP>:9090`
  （手冊用 Rosbridge，**不要**安裝或使用 foxglove_bridge / port 8765）
- [ ] 確認下列 topic **存在**、**型別一致**，不一樣就改 `config/real.yaml` 的 `topics:` / `types:`：

  | 用途 | topic | 型別 | 確認 |
  |---|---|---|---|
  | 輪子 | `/base_controller/cmd_vel` | `geometry_msgs/msg/TwistStamped`（還是 `Twist`？） | [ ] |
  | 手臂 | `/arm_controller/joint_trajectory` | `trajectory_msgs/msg/JointTrajectory` | [ ] |
  | 相機 | `/camera/color/image_raw/compressed` | `sensor_msgs/msg/CompressedImage` | [ ] |
  | LiDAR | `/scan` | `sensor_msgs/msg/LaserScan` | [ ] |
  | 手臂角度 | `/joint_states` | `sensor_msgs/msg/JointState` | [ ] |

- [ ] 相機畫面看得到，確認相機朝哪個方向（夾爪那一側？）
- [ ] LiDAR 點雲看得到。用手擋在夾爪前方，確認 LaserScan 的 0° 是不是夾爪方向（不是的話改 `lidar.angle_offset_deg`）
- [ ] **`/joint_states` 的數值**：確認 `name` 有三個 joint，`position` 是 rad（應該大約在 0.5～4.2 之間；夾爪 168～240° = 2.93～4.19 rad）
- [ ] 拍下 Foxglove 的 topic 清單畫面

---

## 3. 依序執行現場腳本

在筆電的專案根目錄執行。每個會動的步驟前，程式都會等你按 Enter（s = 跳過，q = 結束），**隨時可以按 Ctrl+C 停車**。

### 3-1. 只檢查感測器（車子和手臂都不動）
```powershell
.\.venv\Scripts\python.exe wildbot_workspace/team/field/check_real.py --ip <機器人IP> --skip wheels arm
```
- [ ] 相機 PASS，打開 `logs/<時間>_check_real/images/` 確認畫面
- [ ] LiDAR PASS，射線數、範圍合理

### 3-2. 第一次動手臂前 ⚠
- [ ] **先在 Foxglove 看 `/joint_states` 的數值，確認是 rad**（見第 2 節）
- [ ] 確認手臂周圍沒有人和東西，有人扶著車
- [ ] check_real 的手臂測試順序（程式自動照這個順序，每步等你確認）：
  1. 程式印出 `/joint_states` 原始值和換算後的角度 → **核對是否合理**
  2. 送出「目前角度」→ 手臂應該 **完全不動**；有動就回答 `n`，程式會停止手臂測試
  3. axis1 小幅移動 5° 再回來（夾爪不動）
- [ ] 手臂移動時間預設 3 秒（`--arm-seconds 3`），比手冊的 1 秒慢

### 3-3. 完整檢查（含輪子）
- [ ] 第一次測輪子時，**把車子架高讓輪子懸空**，確認方向後再放到地上
```powershell
.\.venv\Scripts\python.exe wildbot_workspace/team/field/check_real.py --ip <機器人IP>
```
- [ ] 輪子：0.1 m/s 前進 0.5 秒（約 5 cm），車子應該往 **夾爪 / 相機方向** 走；反了就改 `drive.linear_sign: -1`
- [ ] 手臂：PASS

### 3-4. 校正
地上用膠帶標出車子的起始位置和車頭方向。
```powershell
.\.venv\Scripts\python.exe wildbot_workspace/team/field/calibrate.py --ip <機器人IP>
```
- [ ] 前進 1 秒：量實際距離（cm），往夾爪方向為正
- [ ] 原地左轉 1 秒：量轉了幾度，逆時針為正
- [ ] 原地右轉 1 秒：量轉了幾度（應該是負的）
- [ ] 手臂（小步模式，預設）：從目前角度開始，一次只動一個關節，每步 10°（`--arm-step` 可改）
  - 每一步前：Enter = 走這一步、`d` = 換方向、`s` = 換下一個關節、`q` = 結束
  - 每一步後回答：`y` = 安全、`n` = 碰到東西（程式會立刻退回上一個安全角度）
  - 夾爪只在 200～240° 之間測（`--gripper-min`），不會接近 168°
  - 最後印出每個關節的「實測安全範圍」，存進 `calibration.json` 的 `arm_safe_ranges`
  - 只想測某個關節：`--arm-joints axis1`；只測手臂：`--skip-drive`
- [ ] 固定姿勢模式（`--poses`）預設不執行；確認安全範圍後真的需要再用
- [ ] 結果存在 `logs/<時間>_calibrate/calibration.json`，程式最後會印出建議的設定修改

### 3-5. 收集資料（給辨識小熊 / 門把用）
```powershell
.\.venv\Scripts\python.exe wildbot_workspace/team/field/collect_data.py --ip <機器人IP> --label panda
```
- [ ] 小熊在不同距離、角度、光線下各收一些（換位置時可以用 `--label` 區分，例如 `panda_near`、`panda_far`）
- [ ] 門把、橋、起點也各收一些
- [ ] 按 Ctrl+C 結束，資料在 `logs/<時間>_collect_data_<label>/`

---

## 4. 要問助教的問題

- [ ] **實機 cmd_vel 的 timeout 是多久？斷線時車子會不會自己停？**（我們的程式斷線時送不出零速，只能靠這個）
- [ ] **輪子指令的單位**：`linear.x` 是 m/s、`angular.z` 是 rad/s 嗎？最大速度多少？
- [ ] cmd_vel 是 `Twist` 還是 `TwistStamped`？`header.stamp` 填 0 可以嗎？（我們預設填 0，避免時鐘不同步）
- [ ] 有沒有實體的緊急停止按鈕？在哪裡？
- [ ] `/joint_states` 有沒有發布？joint 名稱是什麼？
- [ ] 手臂各 joint 的 0° 在哪個位置？哪些姿勢會撞到車身？
- [ ] LiDAR 的 0° 朝哪個方向？安裝高度？相機的安裝位置和解析度？
- [ ] 可以在自己的筆電直接連 rosbridge（port 9090）嗎？還是要在機器人上跑程式？
- [ ] 比賽當天的流程：可以測試幾次、場地什麼時候開放、程式在哪台電腦上跑？
- [ ] 比賽場地和模擬器場景的差異（小熊、橋、門的位置與尺寸）

---

## 5. 要拍的照片 / 要量的數據

照片：
- [ ] 車子整體：前、後、左、右、上方各一張
- [ ] 夾爪特寫（張開 / 闔起）、相機和 LiDAR 的安裝位置
- [ ] 手臂在 calibrate 各固定姿勢時的樣子（對照角度）
- [ ] 場地全景、起點（藍色 parking）、小熊、橋（含坡道）、門與門把
- [ ] SSH / Docker / `00_start_all.sh` 的畫面、Foxglove 的 topic 清單
- [ ] 機器人上的標籤（型號、IP 等）

量測（公分）：
- [ ] 車長、車寬、車高；輪距
- [ ] 相機高度、LiDAR 高度（LiDAR 掃描平面會不會掃到小熊 / 橋 / 門把？）
- [ ] 夾爪全開寬度、小熊尺寸
- [ ] 門把高度、門寬、橋寬、坡道長度與高度

---

## 6. 離開前

- [ ] 所有程式都已結束（Ctrl+C），車子停止
- [ ] 依助教指示關閉 `00_start_all.sh` / Docker
- [ ] **備份 `wildbot_workspace/team/logs/`**（logs 不會進 git，複製到雲端硬碟或隨身碟）
- [ ] 把確認過的值更新到 `config/real.yaml`（刪掉「待現場確認」），並把重要參數寫進 `CLAUDE.md` 的「已實測確認的參數」
- [ ] commit 並 push 到 team repo
