# wildbot-team

實體人工智慧期末專案（WildBot）的團隊程式。
這個 repo 只放我們自己寫的 Python 程式，**不包含**老師的 Unity 專案，
要放進老師專案的 `wildbot_workspace/team/` 資料夾裡使用。

## 檔案說明

| 檔案 | 用途 |
|---|---|
| `robot.py` | 共用模組：輪子、相機、LiDAR、手臂的統一介面（任務程式都用它，不要自己開 socket） |
| `ws_server.py` | WebSocket 伺服器（Python 當伺服器，Unity 連進來） |
| `config_util.py` | 讀取 `config/*.yaml` 設定檔 |
| `config/sim.yaml` | Unity 模擬用的參數（port、速度上限、手臂範圍…） |
| `config/real.yaml` | 實體車用的參數（尚未完成，TODO） |
| `check_robot.py` | 自動檢查：連線、相機、LiDAR、前進、轉向、手臂 |
| `rosbridge.py` | 實機用的 rosbridge 客戶端（含 `--dry-run` 用的假連線） |
| `field/` | 現場（實機）腳本：`check_real.py`、`calibrate.py`、`collect_data.py`，以及 `CHECKLIST.md` |
| `CLAUDE.md` | 專案規則與 Claude Code 工作說明 |
| `logs/` | 每次執行的紀錄（自動產生，不進 git） |

## 第一次設定（每位組員做一次）

以下都在 Windows PowerShell 執行。需要先安裝：
[Git](https://git-scm.com/)（含 Git LFS）、[Python 3.12](https://www.python.org/downloads/)、Unity 2023.1.22f1。

### 1. 下載老師的專案（含 Git LFS 大檔）

```powershell
git lfs install
git clone https://github.com/LEO5166888/PhysicalAI_final_project.git
cd PhysicalAI_final_project
git lfs pull
```

### 2. 把這個 repo clone 到 `wildbot_workspace/team/`

在 `PhysicalAI_final_project` 資料夾裡執行：

```powershell
git clone https://github.com/yennyyy2323/wildbot-team.git wildbot_workspace/team
```

（這是私人 repo，第一次會跳出瀏覽器要你登入 GitHub；要先請 repo 擁有者把你加為 collaborator。）

### 3. 讓老師的 repo 忽略 team/ 和 .venv/

我們**不修改老師的 `.gitignore`**，改寫在外層 repo 自己的 `.git/info/exclude`（只存在你的電腦，不會被 commit）。
在 `PhysicalAI_final_project` 資料夾裡執行：

```powershell
Add-Content -Path .git/info/exclude -Encoding ascii -Value "", "# Team local setup", "/wildbot_workspace/team/", "/.venv/"
```

確認：執行 `git status`，不應該再看到 `wildbot_workspace/team/` 和 `.venv/`。

### 4. 建立 Python 虛擬環境並安裝套件

在 `PhysicalAI_final_project` 資料夾（專案根目錄）執行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install numpy scipy Pillow opencv-python matplotlib PyYAML
```

確認：

```powershell
.\.venv\Scripts\python.exe -c "import numpy, scipy, PIL, cv2, matplotlib, yaml; print('OK')"
```

（如果 PowerShell 不允許執行 `Activate.ps1`，就直接用 `.\.venv\Scripts\python.exe` 執行，不需要 activate。）

### 5.（使用 Claude Code 的組員）讓 Claude 讀到專案規則

在專案根目錄建立 `CLAUDE.md`，內容只有一行，指向 team 裡的版本：

```powershell
Set-Content -Path CLAUDE.md -Encoding utf8 -Value "@wildbot_workspace/team/CLAUDE.md"
```

也可以把 `/CLAUDE.md` 加進第 3 步的 `.git/info/exclude`，讓老師的 repo 不顯示它。

## 執行檢查程式

1. 先跑 Python（在專案根目錄）：

   ```powershell
   .\.venv\Scripts\python.exe wildbot_workspace/team/check_robot.py
   ```

2. 看到「等待 Unity 連線」後，在 Unity 開啟場景（例如 `Assets/Scenes/Task1_Panda`）並按 **Play**。
3. 結果會印在畫面上，也會存到 `wildbot_workspace/team/logs/<時間>_check_robot/summary.txt`。

常用選項：

| 選項 | 說明 |
|---|---|
| `--no-drive` | 不讓車子移動（只測連線、相機、LiDAR） |
| `--no-arm` | 不動手臂 |
| `--config real` | 改用實體車設定（尚未完成） |

注意：
- 同一個 port 同時只能有一個程式，跑我們的程式前要先關掉老師的 `sensor_test` 範例。
- Unity 停止 Play 再重新 Play 時，Python 會自動接受新連線，不用重開。
- 不要按 Unity 的 Tools → Enable Python … Test（會修改場景）。

## 日常使用 git

```powershell
cd wildbot_workspace/team
git pull                      # 開始工作前先拿最新版
git status                    # 看改了哪些檔案
git add <檔案>
git commit -m "說明這次改了什麼"
git push
```

`git` 指令要在 `wildbot_workspace/team/` 裡執行才會作用在這個 repo；
在專案根目錄執行的是老師的 repo（請不要 commit 到老師的 repo）。
