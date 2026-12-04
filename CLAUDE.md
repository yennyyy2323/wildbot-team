# WildBot 期末專案（實體人工智慧）— Claude 工作說明

> 這份檔案放在 team repo（wildbot-team）裡，組員都有同一份。
> 專案根目錄的 CLAUDE.md 只有一行 `@wildbot_workspace/team/CLAUDE.md`，指向這裡。
> 以下路徑都是相對於「專案根目錄」（老師的 PhysicalAI_final_project）。
> 專案目標、進度與優先順序（每次開始工作前先讀）：

@GOALS.md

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
- 場地座標不要寫死在程式裡：用「起點座標系」或 config/tasks.yaml。實體比賽可能從橘色起點出發，
  要能用 `side` 設定鏡像路線（左右轉互換；車子轉軸偏右，鏡像後淨空要重新檢查）。見 GOALS.md 待確認事項。
- 回答一律使用繁體中文。

## 環境
- Windows 11、PowerShell。
- Python 3.12，虛擬環境在專案根目錄 .venv/。
  - 執行方式：`.\.venv\Scripts\python.exe <腳本>`（或先 `.\.venv\Scripts\Activate.ps1`）。
- .venv 已安裝：numpy、scipy、Pillow、opencv-python、matplotlib、PyYAML。
  2026-12-04 經同意加裝（任務 1 用 YOLO）：torch 2.11.0+cu128、torchvision 0.26.0+cu128（RTX 5060 Laptop 8 GB，
  50 系列要 CUDA 12.8 版：`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`）、
  ultralytics 8.4.226。yolov8n 在 GPU 推論 640×480 約 28 ms。組員電腦沒有 NVIDIA GPU 就裝 CPU 版。
- 組員設定步驟見 wildbot_workspace/team/README.md。

## 已實測確認的參數（測試後填寫）
來源：2026-12-02 真實 Unity，Task2_3_BridgeDoor，check_robot（logs/20261202_233059_check_robot）。
- 前進：指令 0.2 m/s × 2 秒，實際 0.381 m（95%）；odom 位置誤差 0.4 cm。laser 前方 = 前進方向（差 0.0°）。
- 轉向方向：robot.py 的 angular > 0 = 左轉（逆時針），方向正確。
- **odom 的 yaw 是「指令累加」，不是量測值**（StandaloneCarKeyboardControl.cs 遠端轉向分支：
  每步把指令角度加進 odometryRotation，再 TeleportRoot）。被牆擋住、物理把車推回去時，
  odom yaw 仍照指令增加 → 會跟實際朝向不一致（實測：odom 57.3°、實際 38.9°）。
  odom 的「位置」才是用實際物理速度積分。
- **遠端轉向的轉軸不在車子中心**：繞 rootBody.transform.position（模型原點）轉，
  位置在 laser 右方約 0.32 m、前方 +0.03 m（2026-12-03 用無碰撞轉向的 debug 真實位置反推，0.30～0.33；
  鍵盤 J/L 才是繞質心）。
  原地轉時整台車繞右側的點掃一圈，laser 會位移約 0.2～0.3 m。
  （check_robot 的轉向測試會列出每次推算的轉軸位置，可再確認。）
- **車身範圍（laser 座標）約 前 0.22（夾爪；前輪 0.11）／後 0.26／左 0.20／右 0.17 m**：後、右由兩次轉向被右牆擋住反推
  （起點走廊左轉卡在 35～39°）；沿右牆走廊**原地左轉會撞牆**，要用弧線轉向離開。見 config/sim.yaml geometry。
- 轉速 0.25～1.0 rad/s 實際轉角都是指令的 101～103%（沒碰撞時），轉速本身不影響準確度。
- **起點貼牆，要先前進再轉**：Task2_3_BridgeDoor 起點 laser 右側 0.36 m、後方 0.44 m
  （車身大多在 laser 後方），直接原地轉會掃到牆，轉向只有指令的 68%。
- 轉向一定要用 LiDAR / 相機做閉迴路，不能只靠時間或 odom yaw；轉之前先檢查四周淨空。
- **相機畫面是車子前方（夾爪那一側），但下方中央約 1/3 被夾爪遮住**，辨識時要遮掉這一塊。
  Play 剛開始手臂可能還在晃，拍照前先等 1～2 秒。
- LiDAR：180 條、間隔 2°、0.05～10 m；Unity 原始角度右正，robot.py 已轉成左正（0° = 前方）。
- 手臂（模擬）：預設 30/150/50，5 秒後誤差約 1.2°。
  各軸（2026-12-04 arm_probe 相機畫面初判，logs/20261204_220409_arm_probe/arm_poses.jpg；側面還沒確認）：
  - axis1（大臂）：60 → 90 → 120 夾爪往下、往車子收，120 完全離開畫面；0 時夾爪伸到前方地面（約 0.5 m 外），
    −30 也離開畫面（方向待側面確認）。⚠ axis1 ≤ 0 夾爪可能碰地。
  - axis2（小臂 / 手腕）：60 夾爪幾乎離開畫面（只剩底座）、100 夾爪板子立起來、130 跟預設差不多。
  - gripper：0 合起來、50 半開（預設）、100 全開、150 爪子往外下翻。**數字越大越開**。
  - 相機不被擋的候選姿勢：120/150/50 或 30/60/50（找熊貓、接近時用，夾之前再放下）。
  - **夾取成功（2026-12-04 23:55，arm_console，logs/20261204_235151_arm_console）**：
    laser 離藍熊貓約 0.42 m → 張開 **95/150/100**（爪子在熊貓頭 / 脖子兩側）→ 夾 **95/150/0**
    → 分段舉起 80 → 60 → 40（gripper 保持 0）。**axis1 越小夾爪越高**；axis1 負數會翻到車頂。
    （之前以為「夾爪最低在 axis1 0」是錯的：0 是往前平伸；90～100 才是垂到車頭前、熊貓頭的高度。）
  - **任務 1 模擬全自主成功（2026-12-05 00:07，logs/20261205_000438_task1）**：辨識（信心 0.90）→ 夾取 → 舉起 → 倒車回藍色區，
    計分點 grasped、home，140.7 秒。夾取要照手動成功的動作順序（100 張開→夾→張開→105→110→95→前進 1 cm→95 夾）；
    0.42 m 第 1 次空夾、往前 3 cm 重夾成功 → grab_dist_m 改 0.38：第 1 次就夾到，82.8 秒（logs/20261205_001204_task1）。
    再改 0.36（夾深一點，0.38 只勾住頭）：一樣第 1 次夾到，85.8 秒（logs/20261205_001816_task1）。
    **快速版（2026-12-05 00:28，logs/20261205_002733_task1）：45.1 秒**。0.36 m 直接 95 張開 → 夾緊（不用撥動），
    舉起 60 → 40；手臂抬起和載入 YOLO 重疊；接近 0.2 m/s。撥動那串留給重夾（穩定版）。
  - **任務 1 不寫死版（2026-12-05 00:42，logs/20261205_004139_task1）：51.7 秒成功**。不用熊貓座標：
    起點繞 laser 原地掃描（motion.spin_about_laser：v = −pivot_left × ω，左轉邊進、右轉邊退，laser 不動）→
    YOLO 框估方位（中位誤差 0.6°）/ 框底估距離（近距離 3 cm）邊看邊開 → 夾 → 原路返回（不反轉掃描轉向）→
    轉到起點座標 90° 倒車到正後方 0.33 m（熊貓在車頭前，落在藍色區）。
    掃描在 +57° 看到藍熊貓估 0.84 m（真 ~0.85）；接近第 2 段估 1.00 m 偏大，第 3 段 0.65 m 後一次開到。
  - 熊貓 YOLO：models/panda_sim.pt（自動標註 1013 張、608 框；precision 0.986 / recall 0.932 / mAP50 0.958）。
    相機擬合（label_panda.py）：laser 後 0.06 m、高 0.28 m、俯角 15.5°、焦距 408 px。
  - 老師的實體 YOLO（models/teacher_real.pt，不進 git）：black_bear / purple_panda_figure / red_bar / robot。
  - 任務 3 門把：COCO yolov8n 把門把末端圓球認成 sports ball（0.7～0.8），可能不用訓練。
- **橋（2026-12-04，logs/20261204_172330_task2）**：坡道起點有約 8 cm 近乎垂直的台階（bridge_new.fbx），
  0.12、0.25 m/s 會卡住，0.40 m/s 衝得過（鍵盤 I 0.5 m/s 也可以）。
  上坡時車身**保持水平**（遠端驅動把角速度歸零），是整台車被往上推；前方 LiDAR 一路正常。
  laser 升到平台附近（y≈0.55）後 LiDAR **高過外圍矮牆**，命中率 97% → 7%，只看得到門那面高牆（−x）和兩個大骰子
  → 在橋上不能靠前方 LiDAR 防撞或量距離；命中率可以當「是否在平台上」的判斷。
- **任務 2 上橋＋下橋（on_bridge、off_bridge）已穩定**（2026-12-04，climb / cross_descend 都用 drive_line）：
  連跑 2 次平台左右偏 +0.016 m、下橋後 −0.005 m，約 30.5 秒（logs/20261204_182251_task2、20261204_182449_task2）。
  改之前直走上坡會因對準時朝向差約 3° 一路偏到 −0.09 m。
- **任務 2 模擬全程成功（2026-12-04，logs/20261204_193943_task2）**：計分點 on_bridge、off_bridge、home，79.9 秒。
  停車後車身（俯視外形）離藍色區四邊 x 0.122 / 0.108、y 0.045 / 0.035 m，整台在區內。
  - **遠端轉向後 odom 位置會偏幾公分**（瞬移旋轉沒算進速度積分）：弧線轉向後 odom 比真實多偏 3.3 cm。
    通道裡改用右側下牆垂直距離量左右偏差（drive_line 的 lateral_source），停車時牆量 0.000、odom 量 +0.011。
  - 弧線（指令 laser 半徑 0.30）實際只走約 0.25 m，結束時離通道中線 5～8 cm，由通道修回。
  - 加速後（平地 0.25 m/s、弧線 0.20 m/s、原地轉 0.6 rad/s）：59.7 秒，停車精度不變
    （車身離藍色區 x 0.122 / 0.108、y 0.050 / 0.029 m；logs/20261204_195846_task2）。
- 藍色起點區（俯視截圖量，126 px/m）：約 0.60 × 0.60 m，地圖 x 1.19～1.79、y 1.35～1.94（離兩面牆約 6 cm）；
  車子俯視外形約 長 0.51 × 寬 0.37 m（含夾爪）。
- **場地障礙物（Task2_3_BridgeDoor，地圖座標，詳見 config/tasks.yaml field_task2_3）**：
  - 大骰子 A（俯視圖右上）：外框 x −1.61～−0.80、y 0.71～1.51；骰子 B（左上）：x −1.21～−0.40、y −1.50～−0.70。
  - **骰子在 LiDAR 高度的切面比實際外形小**（A 在 LiDAR 上只到 y 1.37，俯視外框到 1.51），
    LiDAR 防撞看不出會擦到 → 規劃路線用俯視外框再加安全距離避開。
    2026-12-04 從起點沿 y≈1.64 直走擦到骰子 A（logs/20261204_175359_measure_front）。
  - 下牆旁通道的兩個小方塊（橘 (1.44, −0.81)、藍 (1.44, 0.79)）LiDAR 看不到，待確認是否只是地上標記。
- **車頭前緣分高低兩種（2026-12-04）**：
  - 低處（前輪／車身，碰矮牆）：laser 前 **0.11 m**（measure_front 垂直碰下牆，正前方 0.110、真實驗算 0.115；
    logs/20261204_180304_measure_front），跟 URDF 前輪前緣一致。
  - 高處（夾爪，比矮牆高、會伸到矮牆上方）：laser 前約 **0.22 m**（俯視截圖 0.205 ± 0.02）。碰骰子、門等高物以它為準。
  - LiDAR 分不出障礙物高低 → 防撞、淨空預設都用夾爪（footprint_m 前 0.22）；只有確定是矮牆（停進藍色區）
    才用 low=True（footprint_low_front_m 0.11）。
  - 第一次量測（logs/20261204_175359_measure_front）擦到骰子被推歪 20°，無效。
