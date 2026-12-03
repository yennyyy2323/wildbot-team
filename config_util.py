"""讀取 config/*.yaml 設定檔。

如果有安裝 PyYAML 就用 PyYAML；沒有的話用下面這個「簡化版 YAML 讀取器」。
簡化版只支援我們設定檔用到的語法：
    key: value            # 註解
    section:              # 巢狀（用 2 個空白縮排）
      key: value
      list: [1, 2, 3]     # 單行串列
值會自動轉型：整數、小數、true/false、null、加引號的字串、一般字串。
"""

from pathlib import Path

TEAM_DIR = Path(__file__).resolve().parent
CONFIG_DIR = TEAM_DIR / "config"


def _strip_comment(line):
    """去掉 # 後面的註解（引號內的 # 不算）。"""
    quote = None
    for index, char in enumerate(line):
        if char in "\"'":
            if quote is None:
                quote = char
            elif quote == char:
                quote = None
        elif char == "#" and quote is None:
            return line[:index]
    return line


def _parse_scalar(text):
    """把字串轉成對應的 Python 型別。"""
    text = text.strip()
    if text == "":
        return None
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        return [] if not inner else [_parse_scalar(item) for item in inner.split(",")]
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    lowered = text.lower()
    if lowered in ("true", "yes", "on"):
        return True
    if lowered in ("false", "no", "off"):
        return False
    if lowered in ("null", "none", "~"):
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def _parse_simple_yaml(text):
    root = {}
    # stack 裡放 (縮排數, 對應的 dict)
    stack = [(-1, root)]
    for number, raw in enumerate(text.splitlines(), start=1):
        line = _strip_comment(raw).rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        if "\t" in line[:indent]:
            raise ValueError(f"第 {number} 行：請用空白縮排，不要用 Tab")
        key, sep, value = line.strip().partition(":")
        if not sep:
            raise ValueError(f"第 {number} 行：缺少冒號 → {raw!r}")
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        key = key.strip()
        if value.strip() == "":
            child = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(value)
    return root


def load_config(name_or_path="sim"):
    """讀取設定檔。

    name_or_path 可以是 "sim"、"real"（會去 team/config/ 找 .yaml），
    或是一個完整的檔案路徑。回傳 dict。
    """
    path = Path(name_or_path)
    if not path.suffix:
        path = CONFIG_DIR / f"{name_or_path}.yaml"
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # 有裝 PyYAML 就用正式版
        data = yaml.safe_load(text)
    except ImportError:
        data = _parse_simple_yaml(text)
    data["_config_path"] = str(path)
    return data


def deep_merge(base, override):
    """遞迴合併兩個 dict：override 的值蓋掉 base（dict 會往下合併，其他型別直接取代）。回傳新的 dict。"""
    result = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


TASK_SECTIONS = ("task_timeout_sec", "retry", "recovery", "tasks")


def load_task_config(robot_cfg):
    """任務層設定：config/tasks.yaml（sim / real 共用）再被 robot_cfg（sim.yaml / real.yaml）裡
    同名區段覆蓋。回傳合併後的完整設定（包含 robot_cfg 的其他區段，例如 geometry、monitors）。"""
    tasks = load_config(CONFIG_DIR / "tasks.yaml")
    tasks.pop("_config_path", None)
    overrides = {k: robot_cfg[k] for k in TASK_SECTIONS if k in robot_cfg}
    merged = deep_merge(robot_cfg, deep_merge(tasks, overrides))
    return merged