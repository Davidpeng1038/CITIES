"""Section 4.6: Phase-B gate for all 26 station areas and Table 4 (causes of
failure, deployment decisions and release / deferral / rejection conditions).

Gate (B2-B6): flags = AOA share < a_min or > r_max of the probe above the
training 99th percentile; |b_probe| <= c*tau and no flag -> release;
c*tau < |b| <= tau and no flag -> release + observe; otherwise calibrate with
weighted retraining (k = 30, w = 10) and validate on the next m = 10 post-split
labels (|b_V| <= tau -> release after calibration).

Failing-unit categories are rule-based encodings of the paper's criteria:
  C (defer): probe not reliable -- k_eff = k/[1+(k-1)rho_bar] < k_req, |probe -
     post-split| > tau, n_pre < 300 (sparse), AOA < 50%, or borderline failure
     (-0.05 < R2 <= 0 with |b| < tau);
  B (conditional): structural shift or out-of-range targets -- calibrated MAPE
     > 25%, rho < .60, MAE reduction < 20% or > 20% above training p99;
  A (release after calibration): otherwise (level shift dominates).
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

import common as C
import s03_taiwan_diagnostics as S3
import s05_calibration as S5

RAIL_NOTES = {   # exogenous service changes cited in Sections 1 and 5 of the paper
    "Pingtung": "New THSR station planned in Liukuaicuo (different hub): redefine the unit and re-probe.",
    "Yingge": "Sanying Line opened 30 Jun 2026: service change triggers R4; rerun Phase A.",
    "Changhua": "Tianzhong branch line (completion brought forward to 2029): R4 at opening.",
    "Yilan": "THSR extension approved Jul 2026: new THSR station requires its own probe.",
}


def k_required(sigma_w, delta=0.10, beta=0.05):
    return (norm.ppf(1 - beta) * sigma_w / delta) ** 2


def run():
    U = S3.run().set_index("station")
    L = S5.run()
    wr = L[(L.method == "Weighted retraining (w = 10)") & (L.k == C.K_MIN)].set_index("station")
    k_req = k_required(U.sigma_w.median())
    tau = C.TAU * 100
    G = []
    for s, r in U.iterrows():
        flags = []
        if r.aoa < C.A_MIN * 100:
            flags.append("AOA")
        if r.probe_share_above_p99 > C.R_MAX * 100:
            flags.append("range")
        b = abs(r.probe_bias)
        if not flags and b <= C.C_OBS * tau:
            gate = "Release"
        elif not flags and b <= tau:
            gate = "Release + observe"
        else:
            gate = "Calibrate"
        cal_mape = wr.loc[s, "mape"] if gate == "Calibrate" else np.nan
        b6 = wr.loc[s, "bias_v"] if gate == "Calibrate" else np.nan
        k_eff = C.K_MIN / (1 + (C.K_MIN - 1) * r.rho_bar)
        G.append(dict(station=s, fail=r.fail, probe_bias=r.probe_bias, post_bias=r.post_bias,
                      flags="+".join(flags) or "—", gate=gate, calibrated_mape=cal_mape,
                      b6_bias_next10=b6,
                      b6_pass=(abs(b6) <= tau) if gate == "Calibrate" else np.nan,
                      missed_failure=bool(r.fail and gate != "Calibrate"),
                      sigma_w=r.sigma_w, rho_bar=r.rho_bar, k_eff=k_eff))
    G = pd.DataFrame(G)
    G.round(4).to_csv(C.TAB / "Table4b_gate_decisions_all_stations.csv", index=False)
    n_cal = int((G.gate == "Calibrate").sum())
    print(f"gate: {n_cal} calibrate; released directly: "
          f"{', '.join(G[G.gate != 'Calibrate'].station)}; missed failures: {int(G.missed_failure.sum())}")

    rows = []
    for s in C.STATIONS:
        r, g = U.loc[s], G.set_index("station").loc[s]
        if not r.fail:
            continue
        ev = [f"bias {r.bias:+.1f}%", f"MAE −{r.mae_reduction:.1f}% after removing the area mean",
              f"ρ = {r.rho:.2f}"]
        causes = []
        if r.mae_reduction >= 30:
            causes.append("Level shift")
        if r.rho < 0.6 or r.mae_reduction < 20:
            causes.append("structural shift")
        if r.aoa < C.A_MIN * 100:
            causes.append(f"covariate shift (AOA {r.aoa:.1f}%)")
        if r.share_above_p99 > 20:
            causes.append(f"targets outside training range ({r.share_above_p99:.1f}% > p99)")
        if r.n < 1000:
            causes.append(f"sparse transactions ({r.n})")
        if g.k_eff < k_req:
            causes.append(f"clustered probe (ρ̄ = {r.rho_bar:.3f}, k_eff = {g.k_eff:.1f})")
        if abs(r.probe_bias - r.post_bias) > tau:
            causes.append(f"probe/post-split disagree ({r.probe_bias:+.1f} vs {r.post_bias:+.1f})")
        if r.sigma_w > 0.5:
            causes.append(f"extreme relative errors in probe (σ_w = {r.sigma_w:.2f})")
        cal = g.calibrated_mape
        borderline = (r.r2_losao > -0.05) and abs(r.bias) < tau
        defer = [g.k_eff < k_req, abs(r.probe_bias - r.post_bias) > tau, r.n_pre < 300,
                 r.aoa < 50, borderline]
        cond = [cal > 25 if np.isfinite(cal) else False, r.rho < 0.6, r.mae_reduction < 20,
                r.share_above_p99 > 20]
        if any(defer):
            cat = "C: defer"
            why = []
            if g.k_eff < k_req:
                why.append(f"spread the probe until k_eff ≥ {k_req:.0f}; R2 if 1/ρ̄ stays below")
            if abs(r.probe_bias - r.post_bias) > tau:
                why.append("extend the probe period (drift)")
            if r.n_pre < 300:
                why.append("extend the probe period; sparse market")
            if r.aoa < 50:
                why.append("rerun Phase A with comparable building types")
            if borderline:
                why.append("cover with observation band and B7 monitoring")
            cond_txt = "; ".join(why)
        elif any(cond):
            cat = "B: conditional deployment"
            cond_txt = (f"Only for uses tolerating ≥ {cal:.1f}% error; local retraining or "
                        "random-slope model" + ("; R3 for high-price segment" if r.share_above_p99 > 20 else ""))
        else:
            cat = "A: release after calibration"
            cond_txt = "Release and observe after passing B6" + \
                ("" if g.b6_pass is True or g.b6_pass == 1 else " (B6 not passed: recalibrate)") + \
                "; R1 if calibrated error exceeds the tolerance δ"
        if s in RAIL_NOTES:
            cond_txt += ". " + RAIL_NOTES[s]
        rows.append({"Station area": C.short(s),
                     "Main cause of failure (evidence)": ("; ".join(causes)[:1].upper() + "; ".join(causes)[1:]) + " (" + "; ".join(ev) + ")",
                     "Deployment decision": cat + (f" (calibrated MAPE {cal:.1f}%)" if np.isfinite(cal) else ""),
                     "Conditions for release, deferral or rejection": cond_txt})
    T = pd.DataFrame(rows).sort_values("Deployment decision", kind="stable")
    note = (f"τ = {tau:.0f}%, c = {C.C_OBS}, k = {C.K_MIN}, a_min = {C.A_MIN:.0%}, r_max = {C.R_MAX:.0%}, "
            f"m = {C.M_VAL}. Required probe size from median σ_w = {U.sigma_w.median():.2f} and "
            f"δ = 10 pp (β = 5%): k ≥ {k_req:.1f}. ρ = within-station Spearman correlation; MAE "
            f"reduction after removing the station-area mean residual (oracle); calibrated MAPE from "
            f"weighted retraining at k = 30. Gate: {n_cal} station areas calibrated, "
            f"{int(G.missed_failure.sum())} failures released without calibration. Categories and "
            "rejection conditions R1–R4 are rule-based recommendations (see module docstring) and "
            "have not been evaluated on post-release data; rail-service notes are exogenous.")
    C.write_table(T, "Table4_deployment_decisions_failing_stations", note,
                  "Table 4. Causes of failure, deployment decisions and rejection conditions for "
                  "failing station areas (Taiwan; LightGBM F0; k = 30; τ = 20%).")


if __name__ == "__main__":
    run()
