# WildBot 期末專案（實體人工智慧）— Claude 工作說明

> 這份檔案放在 team repo（wildbot-team）裡，組員都有同一份。
> 專案根目錄的 CLAUDE.md 只有一行 `@wildbot_workspace/team/CLAUDE.md`，指向這裡。
> 以下路徑都是相對於「專案根目錄」（老師的 PhysicalAI_final_project）。

## 專案背景
- Unity 2023.1.22f1 模擬 + 本機 Python，同一台電腦，透過 127.0.0.1 溝通。
- 場景：Assets/Scenes/Task1_Panda（任務1）、Assets/Scenes/Task2_3_BridgeDoor（任務2、3）。
- 任務（全部需全自主，不可手動控制）：
  1. 相機辨識小熊 → 導航 → 夾取 → 運回藍色起點 parking_blue。
     （老師 PDF 寫「小熊」，就是場景裡的 Panda／熊貓，共 6 隻，夾到任一隻即可。）
  2. 自主上橋、過橋、下橋 → 回藍色起點。
  3. 導航到後門 → 相機辨識門把 → 夾爪「往下壓」門把（不是夾住）→ 推開門。
- 相機、LiDAR、夾爪裝在車後方，但「前進」方向已設定為朝向它們。
- depth_camera 尚未接到 Python，只能用 RGB 相機與 LiDAR。

## 通訊方式（Python 是 WebSocket 伺服器，Unity 是客戶端）
| 通道 | Port | 格式 |
|---|---|---|
| 輪子 | 9090 | publish /wheel_speed，data=[左前,右前,左後,右後]，±500，約 20 Hz 持續送 |
| 相機 | 9091 | request /student/camera/image → base64 JPEG 640x480 |
| LiDAR | 9092 | request /student/lidar/scan → ranges/hits/角度/odom/scanner |
| 手臂 | 9093 | request /student/arm/control {axis1,axis2,gripper} → 約 5 秒後回傳角度 |
- 執行順序：先跑 Python，看到 "Waiting for Unity" 再按 Play。
- 同一個 port 同時只能有一個程式。
- 手臂角度是相對於模型匯入姿勢的偏移，範圍 -150~150，預設 30/150/50；每次指令三個值都會設定，省略的回到預設。
- LiDAR 訊息裡的 scannerX/Z、scannerForwardX/Z 是 Unity 真實位置：只能用於 debug 與報告誤差分析，**不得用於導航控制**。
- LiDAR 訊息裡的 odom*（物理速度里程計）**可以**用於導航。

## 規則
- 不修改老師提供的檔案：Assets/、Packages/、ProjectSettings/、wildbot_workspace/sensor_test/、README.md、.gitignore。
- 不執行 Unity 的 Tools → Enable Python … Test 等會修改場景的選單操作，除非使用者同意。
- Assets/Scripts 裡的 C# 程式只能讀，不能改。
- git 有兩個 repo：
  - 老師的 repo（專案根目錄）：只能執行唯讀指令（git status、git log 等），不可 commit、checkout、修改。
    team/ 和 .venv/ 是寫在外層的 .git/info/exclude 裡排除的（不改老師的 .gitignore）。
  - team repo（wildbot_workspace/team/，remote = wildbot-team）：commit、push 前要先列出檔案、經使用者同意。
- 所有新程式放在 wildbot_workspace/team/。
- 共用模組：wildbot_workspace/team/robot.py；任務程式不要自己開 socket。
- 不自行安裝套件，除非使用者同意。

## 工作原則
- Claude 看不到 Unity 畫面：程式要多印 log，相機畫面與 LiDAR 資料存到 wildbot_workspace/team/logs/<時間戳>/，方便事後分析（logs/ 不進 git）。
- 每次只做一個小步驟，做完說明如何測試，等使用者回報結果再繼續。
- 修改前先說明打算怎麼改。
- 程式碼加中文註解（組員要看懂，之後要寫報告和參加實體競賽）。
- 回答一律使用繁體中文。

## 環境
- Windows 11、PowerShell。
- Python 3.12，虛擬環境在專案根目錄 .venv/。
  - 執行方式：`.\.venv\Scripts\python.exe <腳本>`（或先 `.\.venv\Scripts\Activate.ps1`）。
- .venv 已安裝：numpy、scipy、Pillow、opencv-python、matplotlib、PyYAML。ultralytics 等做 YOLO 時再裝。
- 組員設定步驟見 wildbot_workspace/team/README.md。

## 已實測確認的參數（測試後填寫）
- 輪速 500 = ? m/s；turn>0 = ? 轉向
- LiDAR 角度 0 = ?；角度增加方向 = ?
- 手臂 axis1/axis2/gripper 正方向 = ?
