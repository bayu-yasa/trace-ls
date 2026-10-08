"""Run the complete West Java analysis in the order used for the paper.

Usage (from the repository root, after placing the inputs in data/):
    python scripts/run_all.py [config/westjava.yaml]

Steps: workflow run -> verification with re-execution -> tamper experiment ->
benchmarks -> manuscript value report.  Send the folder outputs/ back to the
co-authors (or zip it) once this finishes; outputs/westjava/manuscript_values.md
contains every number needed for the manuscript.
"""
import subprocess
import sys
from pathlib import Path

cfg = sys.argv[1] if len(sys.argv) > 1 else "config/westjava.yaml"
py = sys.executable
run_dir = "outputs/westjava"


def step(args):
    print("\n>>>", " ".join(args), flush=True)
    r = subprocess.run(args)
    if r.returncode != 0:
        print(f"!! step failed with exit code {r.returncode}")
    return r.returncode


rc = step([py, "-m", "trace_ls", "run", "--config", cfg, "--force"])
if rc != 0:
    sys.exit(rc)
step([py, "-m", "trace_ls", "verify", "--ledger", f"{run_dir}/ledger.jsonl", "--reexecute", cfg,
      "--report", f"{run_dir}/verify_report.json"])
step([py, "-m", "trace_ls", "tamper-test", "--run", run_dir])
step([py, "-m", "trace_ls", "benchmark", "--out", "outputs/benchmark"])
step([py, str(Path(__file__).with_name("report_values.py")), run_dir, "outputs/benchmark"])
print("\nDone. Key file:", f"{run_dir}/manuscript_values.md")
