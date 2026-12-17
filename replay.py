"""Verify the frozen release and replay paper outputs in a fresh directory."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Only check file hashes")
    args = parser.parse_args()
    files = []
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Checksum mismatch: {name}")
        files.append(name)
    print(f"Verified {len(files)} files", flush=True)
    if args.verify:
        return
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=runs, prefix="replay-"))
    print(work, flush=True)
    for name in files:
        if "outputs" not in Path(name).parts and name != "table3.tex":
            (work / name).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(ROOT / name, work / name)

    def run(folder, *cmd):
        subprocess.run([sys.executable, *cmd], cwd=work / folder, check=True)

    run("saved_results", "-m", "unittest", "discover", "-s", "tests")
    run("saved_results", "scripts/reproduce.py", "results")
    for folder in ("budget", "resources", "cutoff_checks"):
        run(folder, "reproduce.py")
    table = subprocess.check_output([sys.executable, "table3.py"], cwd=work)
    (work / "table3.tex").write_bytes(table)
    for name in ("saved_results/outputs/table1.tex", "resources/outputs/resource_table.tex",
                 "table3.tex"):
        if (work / name).read_text() != (ROOT / name).read_text():
            raise SystemExit(f"Table mismatch: {name}")
    import pandas as pd
    values = "saved_results/outputs/figure1_values.csv"
    pd.testing.assert_frame_equal(pd.read_csv(work / values), pd.read_csv(ROOT / values),
                                  rtol=0, atol=1e-10)
    print(f"Figure 1 values and Tables 1–3 verified: {work}")


if __name__ == "__main__":
    main()
