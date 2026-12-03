"""任務層共用模組（設計說明：docs/TASK_ARCHITECTURE.md）。

依賴方向：tasks → core → robot。core 不開 socket、不讀 Unity 欄位、不用 debug 真實位置控制。
"""
