"""入口脚本可执行性回归：防止 `python src/main.py` 再次因 sys.path 缺失而崩溃"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_main_script_help_runs():
    result = subprocess.run(
        [sys.executable, "src/main.py", "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    assert "--api" in result.stdout
