"""Check the dry-run commands without invoking sbatch or touching results."""
import re
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/slurm/otr_test2_submit.sh"


def test_same_model_head_and_resource_rows_as_development():
    rows = lambda p: re.findall(r'^  "(.+\|\d+\|\d\d:\d\d:\d\d)"$', p.read_text(), re.M)
    assert len(rows(SCRIPT)) == 7
    assert rows(SCRIPT) == rows(ROOT / "scripts/slurm/otr21_submit.sh")


def test_dry_run_never_executes_sbatch_or_writes_outputs(tmp_path):
    # Isolated fake repository with empty head-file placeholders, no experimental data.
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "fixture", "--allow-empty"], check=True)
    files = re.findall(r'\|([^|]+\.json)\|', SCRIPT.read_text())
    (tmp_path / "results").mkdir()
    for name in files:
        (tmp_path / "results" / name).touch()
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*") if ".git" not in p.parts)
    result = subprocess.run(["bash", str(SCRIPT)], cwd=tmp_path, check=True, text=True, capture_output=True)
    commands = [shlex.split(line.split(": ", 1)[1]) for line in result.stdout.splitlines() if line.startswith("OTR-21 test2 ")]
    assert len(commands) == 7
    for cmd in commands:
        assert cmd[0] == "sbatch"
        for flag, value in (("--split", "test2"), ("--n-per", "32"), ("--seed", "2026"),
                            ("--k", "20"), ("--n-random", "5"), ("--n-boot", "2000"),
                            ("--out-dir", "results/faithfulness_test2")):
            assert cmd[cmd.index(flag) + 1] == value
    assert "(dry run: nothing submitted)" in result.stdout
    assert before == sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*") if ".git" not in p.parts)
    invalid = subprocess.run(["bash", str(SCRIPT), "--typo"], cwd=tmp_path, capture_output=True)
    assert invalid.returncode == 2
