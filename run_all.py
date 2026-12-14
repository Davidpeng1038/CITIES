"""CITIES/run_all.py -- run every analysis script in code/ in order.

Executes code/s00_*.py ... code/s07_*.py one after another as separate
processes (each script's __main__ recomputes its own outputs), stops at the
first failure, and writes a run log to output/run_all.log.

    python run_all.py                 # run all scripts s00 .. s07
    python run_all.py --from s05      # resume from a given script
    python run_all.py --only s04 s06  # run selected scripts only
    python run_all.py --list          # show the execution order

Environment (optional): DMV_SEEDS=0,1  DMV_THREADS=<cores>

Order and outputs (paper sections):
  s00  Fig. 1-3   conceptual figures                     (3.2, 3.3)
  s01  Taiwan predictions for all validation designs     (cache)
  s02  California random / block / leave-one-county-out  (cache)
  s03  Table 2    failure diagnostics by station area    (4.2)
  s04  Table 1    validation designs                     (4.1)
  s05  Table 3, Fig. 5  few-shot calibration             (4.5)
  s06  Fig. 4     spatial bias maps, Moran's I, equity   (4.3)
  s07  Table 4    deployment decisions                   (4.6)
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
LOG = ROOT / "output" / "run_all.log"
SKIP = {"common.py", "run_all.py"}          # library module / old in-process runner


def scripts():
    return sorted(p for p in CODE.glob("*.py") if p.name not in SKIP)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", help="start at this script prefix, e.g. s05")
    ap.add_argument("--only", nargs="+", help="run only these script prefixes")
    ap.add_argument("--list", action="store_true", help="list scripts and exit")
    a = ap.parse_args()

    todo = scripts()
    if a.start:
        names = [p.name for p in todo]
        idx = next((i for i, n in enumerate(names) if n.startswith(a.start)), None)
        if idx is None:
            sys.exit(f"no script starting with {a.start!r} in {CODE}")
        todo = todo[idx:]
    if a.only:
        todo = [p for p in todo if any(p.name.startswith(o) for o in a.only)]
    if a.list:
        print("\n".join(p.name for p in todo))
        return

    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    with open(LOG, "a", encoding="utf-8") as log:
        log.write(f"\n===== run_all {datetime.now():%Y-%m-%d %H:%M:%S} =====\n")
        for p in todo:
            t0 = time.time()
            head = f"[{p.name}] start"
            print(head, flush=True)
            log.write(head + "\n")
            proc = subprocess.Popen([sys.executable, "-u", str(p)], cwd=CODE, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:
                print("   " + line, end="", flush=True)
                log.write("   " + line)
            proc.wait()
            msg = f"[{p.name}] exit {proc.returncode} ({time.time() - t0:.0f}s)"
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
            if proc.returncode != 0:
                log.write("ABORTED\n")
                sys.exit(f"{p.name} failed -- see {LOG}")
        done = f"all {len(todo)} scripts finished in {time.time() - t_all:.0f}s"
        print(done)
        log.write(done + "\n")
    print(f"figures: {ROOT / 'output' / 'figures'}\ntables:  {ROOT / 'output' / 'tables'}")


if __name__ == "__main__":
    main()
