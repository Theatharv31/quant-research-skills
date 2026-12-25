"""Shared test utilities: run a helper script as a black box over stdin/stdout."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills"


def run_script(skill: str, script: str, payload):
    """Return (exit_code, parsed_stdout_or_None, stderr_text)."""
    path = SKILLS / skill / "scripts" / script
    proc = subprocess.run(
        [sys.executable, "-I", str(path)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    out = json.loads(proc.stdout) if proc.returncode == 0 else None
    return proc.returncode, out, proc.stderr
