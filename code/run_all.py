"""Run the full pipeline in the order of the paper:
3.2 Fig. 1 | 3.3 Fig. 2, Fig. 3 | 4.1 Table 1 | 4.2 Table 2 | 4.3 Fig. 4 |
4.5 Table 3, Fig. 5 | 4.6 Table 4.

Usage:  python code/run_all.py            (uses cached predictions if present)
        python code/run_all.py --force    (recompute everything)
Env:    DMV_SEEDS=0,1   DMV_THREADS=2
"""
import sys
import time

import common as C
import s00_concept_figures as S0
import s01_taiwan_predictions as S1
import s02_california as S2
import s03_taiwan_diagnostics as S3
import s04_table1 as S4
import s05_calibration as S5
import s06_spatial_equity as S6
import s07_deployment_decisions as S7

if __name__ == "__main__":
    force = "--force" in sys.argv
    t = time.time()
    print("[3.2] Fig. 1");               S0.fig1()
    print("[3.3] Fig. 2, Fig. 3a/b");    S0.fig2(); S0.fig3a(); S0.fig3b()
    print("[data] Taiwan / California"); C.load_taiwan(); C.load_california()
    S1.run(force); S2.run(force)
    print("[4.1] Table 1");              U = S3.run(force); S4.run()
    print("[4.2] Table 2");              S3.table2(U)
    print("[4.3] Fig. 4");               S6.run()
    print("[4.5] Table 3, Fig. 5");      L = S5.run(force); S5.table3(L)
    S5.fig5(L, dict(zip(U.station, U.fail)))
    print("[4.6] Table 4");              S7.run()
    print(f"done in {time.time() - t:.0f}s -> {C.OUT}")
