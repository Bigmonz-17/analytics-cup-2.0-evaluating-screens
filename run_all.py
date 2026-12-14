"""Run the whole pipeline: measures -> results -> figures.

    python run_all.py                      # data in ./opendata-basketball
    python run_all.py --data-repo PATH     # data elsewhere
"""
import argparse
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--data-repo", default="opendata-basketball",
                help="local clone of github.com/SkillCorner/opendata-basketball (with Git LFS files)")
args = ap.parse_args()
repo = Path(args.data_repo)
gz = next((repo / "data" / "matches").glob("*/*_tracking_data.jsonl.gz"), None)
if gz is None or gz.stat().st_size < 1_000_000:
    sys.exit(f"Tracking files not found or still Git LFS pointers in {repo}. "
             "Run `git lfs install` and `git lfs pull` inside the data repo.")

steps = [["build_measures.py", "--data", str(repo / "data" / "matches")],
         ["analysis.py"],
         ["figures.py", "--data", str(repo / "data")]]
Path("output").mkdir(exist_ok=True)
for step in steps:
    print(f"\n>>> python {' '.join(step)}")
    res = subprocess.run([sys.executable, *step], capture_output=True, text=True, check=True)
    print(res.stdout)
    if step[0] == "analysis.py":
        Path("output/results.txt").write_text(res.stdout, encoding="utf-8")
