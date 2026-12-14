"""The full-run wrapper's resume branch, run under the dev shell's bash.

The shell that ``nix develop`` provides has no ``compgen`` builtin, so a
wrapper that uses it fails on every resume and the job quietly becomes a
fresh run.  Stub ``python`` and ``pgrep`` commands stand in for training and
the GPU check so this test only exercises the wrapper's own logic.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STUB = """#!{python}
import json
import sys
from pathlib import Path

run = Path({run!r})
calls = run / "stub-calls.txt"
with calls.open("a", encoding="utf-8") as handle:
    handle.write(" ".join(sys.argv[1:]) + "\\n")

args = sys.argv[1:]
if args[:1] == ["-"]:
    print(json.loads(Path(args[1]).read_text()).get("status", "unknown"))
    raise SystemExit(0)

if "-m" in args and args[args.index("-m") + 1] == "keyboard_model.train":
    run_dir = Path(args[args.index("--run") + 1])
    Path(args[args.index("--log") + 1]).write_text(
        "stub training log\\n", encoding="utf-8"
    )
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["status"] = "finished"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (run_dir / "best.pt").write_bytes(b"checkpoint")
    (run_dir / "gguf").mkdir(exist_ok=True)
    (run_dir / "gguf" / "model-q6_k.gguf").write_bytes(b"gguf")
    (run_dir / "evaluation.json").write_text("{{}}\\n", encoding="utf-8")
raise SystemExit(0)
"""


def _run_wrapper(tmp_path, run_dir):
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir(exist_ok=True)
    stub = stub_dir / "python"
    stub.write_text(
        STUB.format(python=sys.executable, run=str(run_dir)), encoding="utf-8"
    )
    stub.chmod(0o755)
    # Do not wait for a real training job that happens to be running.
    pgrep = stub_dir / "pgrep"
    pgrep.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    pgrep.chmod(0o755)

    environment = dict(os.environ)
    environment["PATH"] = f"{stub_dir}{os.pathsep}{environment['PATH']}"
    environment["RUN"] = str(run_dir)
    environment["CONFIG"] = str(ROOT / "configs" / "full.toml")
    bash = shutil.which("bash") or "bash"
    return subprocess.run(
        [bash, str(ROOT / "scripts" / "full_run.sh")],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_the_wrapper_resumes_a_stopped_run(tmp_path):
    run_dir = tmp_path / "wrap-run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(
        json.dumps({"status": "stopped", "training": {"steps": 5}}),
        encoding="utf-8",
    )
    (run_dir / "step-000005.pt").write_bytes(b"checkpoint")

    result = _run_wrapper(tmp_path, run_dir)

    assert result.returncode == 0, result.stdout + result.stderr
    calls = (run_dir / "stub-calls.txt").read_text(encoding="utf-8")
    assert "keyboard_model.train" in calls, calls
    assert "--resume" in calls, calls
    assert "keyboard_model.export" not in calls, calls
    assert "keyboard_model.evaluate" not in calls, calls
    assert (run_dir / "best.pt").is_file()
    assert "done: " in result.stdout


def test_the_wrapper_skips_a_finished_run(tmp_path):
    run_dir = tmp_path / "done-run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(
        json.dumps({"status": "finished", "training": {"steps": 5}}),
        encoding="utf-8",
    )
    (run_dir / "step-000005.pt").write_bytes(b"checkpoint")
    (run_dir / "best.pt").write_bytes(b"checkpoint")
    (run_dir / "gguf").mkdir()
    (run_dir / "gguf" / "model-q6_k.gguf").write_bytes(b"gguf")
    (run_dir / "evaluation.json").write_text("{}\n", encoding="utf-8")

    result = _run_wrapper(tmp_path, run_dir)

    assert result.returncode == 0, result.stdout + result.stderr
    calls = (run_dir / "stub-calls.txt").read_text(encoding="utf-8")
    assert "keyboard_model.train" not in calls, calls
    assert "keyboard_model.export" not in calls, calls
    assert "keyboard_model.evaluate" not in calls, calls
    assert "training already finished" in result.stdout
    assert "done: " in result.stdout
