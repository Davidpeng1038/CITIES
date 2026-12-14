"""Conceptual figures: Fig. 1 (taxonomy, Sec. 3.2), Fig. 2 (DMV framework) and
Fig. 3a/3b (two-phase workflow, Sec. 3.3).  Pure matplotlib, no data."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

import common as C

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
BLUE, RED, ORANGE, GREY, PURPLE, GREEN, TEAL, GOLD, PARAM = (
    "#2c62ad", "#c0392b", "#d4801c", "#555555", "#6a4c9c", "#2e8b57", "#1f6f78",
    "#b8860b", "#b5651d")
FILL = {BLUE: "#ecf1f9", RED: "#f9eaea", ORANGE: "#fbf3e8", PURPLE: "#f0ecf7",
        GREEN: "#eaf4ee", "k": "#f2f2f2", PARAM: "#fcf2e2"}


def box(ax, x, y, w, h, ec, fc="white", lw=2.2, ls="-", r=0.12, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                ec=ec, fc=fc, lw=lw, ls=ls, zorder=z))


def arrow(ax, x0, y0, x1, y1, c=GREY, lw=2, ls="-", head=True):
    ax.annotate("", (x1, y1), (x0, y0), zorder=1,
                arrowprops=dict(arrowstyle="-|>" if head else "-", color=c, lw=lw, ls=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=14))


def line(ax, xs, ys, c=GREY, lw=2, ls="-"):
    ax.plot(xs, ys, color=c, lw=lw, ls=ls, zorder=1, solid_capstyle="butt")


def canvas(w, h, figw):
    fig, ax = plt.subplots(figsize=(figw, figw * h / w))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(C.FIG / f"{stem}.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", stem)


# --------------------------------------------------------------- Figure 1
def fig1():
    fig, ax = canvas(13.6, 9.8, 11)
    cx = [3.9, 7.7, 11.5]
    box(ax, 4.9, 8.6, 5.6, 0.95, "#222222", lw=2.6)
    ax.text(7.7, 9.07, "Geographic transfer failure", ha="center", va="center",
            fontsize=17, weight="bold", color="#222222")
    line(ax, [7.7, 7.7], [8.6, 7.85])
    line(ax, [cx[0], cx[2]], [7.85, 7.85])
    cols = [(BLUE, "Covariate shift", "$P(x)$ changes\n$P_g(x)\\neq P_{\\mathrm{train}}(x)$",
             "observable\nbefore deployment", "AOA / adversarial\nvalidation",
             "label-free flag (B2);\nforces calibration"),
            (RED, "Level shift", "$\\alpha_g$ changes\n$\\alpha_g\\neq 0$", "needs local\nlabels",
             "Local probe $\\rightarrow$ calibration",
             "$k_{\\mathrm{eff}}\\geq k_{\\min}$ labels (B3–B4);\nlevel shift / EB (B5–B6)"),
            (ORANGE, "Structural shift", "slopes change\n$f_g\\neq f$", "needs labels\nand time",
             "Monitoring $\\rightarrow$ retraining",
             "rank correlation (B7);\nweighted retraining\nor new model")]
    for x, (c, t, eq, lab, t2, body) in zip(cx, cols):
        arrow(ax, x, 7.85, x, 7.2, c)
        box(ax, x - 1.75, 5.35, 3.5, 1.85, c, FILL[c])
        ax.text(x, 6.82, t, ha="center", va="center", fontsize=15, weight="bold", color=c)
        ax.text(x, 6.05, eq, ha="center", va="center", fontsize=14, linespacing=1.5)
        arrow(ax, x, 5.35, x, 4.3, c)
        ax.text(x + 0.13, 4.85, lab, ha="left", va="center", fontsize=13, style="italic", color=c)
        box(ax, x - 1.8, 2.35, 3.6, 1.95, c)
        ax.text(x, 3.85, t2, ha="center", va="center", fontsize=13.5, weight="bold", color=c)
        ax.text(x, 3.05, body, ha="center", va="center", fontsize=12.5, linespacing=1.45)
        line(ax, [x, x], [2.35, 1.95], c)
    line(ax, [cx[0], cx[2]], [1.95, 1.95])
    arrow(ax, 7.7, 1.95, 7.7, 1.55)
    box(ax, 4.9, 0.3, 5.6, 1.25, "#222222", FILL["k"], lw=2.6)
    ax.text(7.7, 1.15, "Deployment decision", ha="center", va="center", fontsize=16, weight="bold")
    ax.text(7.7, 0.6, "Release  /  Observe  /  Calibrate", ha="center", va="center", fontsize=14)
    for y, t in [(6.25, "Source of\nfailure"), (3.4, "Detection\nand\nresponse"), (0.9, "Gate\noutcome")]:
        ax.text(0.05, y, t, ha="left", va="center", fontsize=14, style="italic", color=GREY)
    save(fig, "Fig1_taxonomy_transfer_failure")


# --------------------------------------------------------------- Figure 2
def fig2():
    fig, ax = canvas(10.4, 12.2, 8.6)
    steps = [(BLUE, "Deployment unit", "Where will the model be used?",
              "Fix the deployment scale first: the unit\nlevel at which the model enters a new\nmarket (station area; county)"),
             (PURPLE, "Validation unit", "Hold out what will be deployed",
              "Validation scale = deployment scale:\nleave-one-group-out (+ future period);\nNNDM / kNNDM only within a unit"),
             (PURPLE, "Failure diagnosis", "Does transfer fail, and why?",
              "$R^2_g\\leq 0$ or MAPE $\\geq$ benchmark;\n$e_{ig}=b_g+u_{ig}$ (Eqs. 1–2);\nAOA / adversarial AUC as flags only"),
             (GREEN, "Local probe", "Is the target level shifted here?",
              "$k$ local labels $\\rightarrow$ probe bias $\\hat{b}_g$;\nSE $=\\sigma_w/\\sqrt{k_{\\mathrm{eff}}}$ (Eqs. 4–5):\nsize the probe by $k_{\\mathrm{eff}}$, not $k$"),
             (GREEN, "Calibration", "Correct the level with few labels",
              "Level shift / EB / weighted retraining\n(method chosen in Phase A);\nverified on new labels $V_g$"),
             (GREEN, "Governance decision", "Release, watch, or recalibrate?",
              "$|\\hat{b}_g|\\leq 0.75\\tau$ release; $\\leq\\tau$ watch;\n$>\\tau$ or flag: calibrate;\nrolling monitoring, auditable log")]
    h, gap, top = 1.5, 0.48, 11.95
    ys = [top - h - i * (h + gap) for i in range(6)]
    for i, ((c, t, q, desc), y) in enumerate(zip(steps, ys)):
        box(ax, 0.9, y, 4.45, h, c, FILL[c], lw=2.4)
        ax.add_patch(plt.Circle((1.55, y + h / 2), 0.34, color=c, zorder=3))
        ax.text(1.55, y + h / 2, str(i + 1), ha="center", va="center", fontsize=17,
                color="white", weight="bold", zorder=4)
        ax.text(2.1, y + h - 0.42, t, fontsize=14, weight="bold", color=c, va="center")
        ax.text(2.1, y + 0.42, q, fontsize=11.5, style="italic", va="center")
        box(ax, 5.55, y + 0.07, 3.95, h - 0.14, "#aaaaaa", lw=1.4)
        ax.text(5.68, y + h / 2, desc, fontsize=10.3, va="center", linespacing=1.4)
        line(ax, [5.35, 5.55], [y + h / 2] * 2, "#aaaaaa", 1.3, "--")
        if i < 5:
            arrow(ax, 3.1, y, 3.1, y - gap)
    for (y0, y1, c, lab) in [(ys[0], ys[0] + h, BLUE, "Design"),
                             (ys[2], ys[1] + h, PURPLE, "Phase A\ndevelopment audit"),
                             (ys[5], ys[3] + h, GREEN, "Phase B\ndeployment gate")]:
        line(ax, [9.62, 9.72, 9.72, 9.62], [y0, y0, y1, y1], c, 2.4)
        ax.text(9.95, (y0 + y1) / 2, lab, rotation=90, ha="center", va="center",
                fontsize=13, weight="bold", color=c, linespacing=1.2)
    # feedback loops
    yb = ys[5]
    line(ax, [0.9, 0.62, 0.62], [yb + 0.35, yb + 0.35, ys[3] + h / 2], RED, 1.8, "--")
    arrow(ax, 0.62, ys[3] + h / 2, 0.9, ys[3] + h / 2, RED, 1.8)
    ax.text(0.47, (yb + ys[3] + h) / 2, "rolling bias > $\\tau$: re-probe, recalibrate",
            rotation=90, ha="center", va="center", fontsize=11, style="italic", color=RED)
    line(ax, [0.9, 0.25, 0.25], [yb + 0.12, yb + 0.12, ys[2] + h / 2], GREY, 1.8, "--")
    arrow(ax, 0.25, ys[2] + h / 2, 0.9, ys[2] + h / 2, GREY, 1.8)
    ax.text(0.1, (ys[3] + ys[2]) / 2 + 0.5, "new model version: re-audit", rotation=90,
            ha="center", va="center", fontsize=11, style="italic", color=GREY)
    save(fig, "Fig2_DMV_framework")


# --------------------------------------------------------------- Figure 3a
def fig3a():
    fig, ax = canvas(13.2, 9.2, 11)
    box(ax, 1.2, 7.9, 10.8, 1.15, "#222222", lw=2.6)
    ax.text(6.6, 8.65, "Define the deployment unit (deployment scale) first", ha="center",
            fontsize=15, weight="bold", va="center")
    ax.text(6.6, 8.15, "$\\rightarrow$ the held-out validation unit must be the same unit",
            ha="center", fontsize=14, va="center")
    arrow(ax, 6.6, 7.9, 6.6, 7.5, "#222222")
    box(ax, 0.1, 0.1, 13.0, 7.35, "none", "#ecf1f9", lw=0, r=0.2, z=0)
    ax.text(0.3, 7.05, "PHASE A · Development audit", fontsize=17, weight="bold", color=BLUE,
            va="center")
    ax.text(12.95, 7.05, "once per model version, on labelled source groups", ha="right",
            fontsize=13, style="italic", color=BLUE, va="center")
    cells = [(0.3, 4.6, "A1  LOGO (+ future)",
              "Hold out each group $g$; train on the other\n$G-1$ before the split date; score $g$ after it.\nFailure if $R^2_g\\leq 0$ or MAPE $\\geq$ global mean."),
             (6.7, 4.6, "A2  Error decomposition",
              "$e_{ig}=b_g+u_{ig}$;  MSE$_g=b_g^2+$Var$_g(u)$.\nRecord AOA share, adversarial AUC and\nshare of targets beyond the training range."),
             (0.3, 2.15, "A3  Method selection",
              "Level shift · EB · weighted retraining ·\nGPBoost · multiplicative · local mean,\nunder LOGO + future; nested LOGO for $\\tau$."),
             (6.7, 2.15, "A4  Probe design",
              "Estimate $\\sigma_w$, $\\bar{\\rho}$ and drift $d$ from held-out\ngroups; $k_{\\mathrm{eff}}\\geq[z_{1-\\beta}\\sigma_w/(\\delta-|d|)]^2$\n(Eqs. 4–5) $\\rightarrow$ $k_{\\min}$, $\\tau$.")]
    for x, y, t, b in cells:
        box(ax, x, y, 6.2, 2.2, BLUE, lw=2.4)
        ax.text(x + 0.22, y + 1.82, t, fontsize=15, weight="bold", color=BLUE, va="center")
        ax.text(x + 0.22, y + 0.85, b, fontsize=12.5, va="center", linespacing=1.5)
    arrow(ax, 6.5, 5.7, 6.7, 5.7, BLUE)
    arrow(ax, 6.5, 3.25, 6.7, 3.25, BLUE)
    line(ax, [9.8, 9.8, 3.4], [4.6, 4.45, 4.45], BLUE)
    arrow(ax, 3.4, 4.45, 3.4, 4.35, BLUE)
    arrow(ax, 3.4, 2.15, 3.4, 1.65, BLUE)
    arrow(ax, 9.8, 2.15, 9.8, 1.65, BLUE)
    box(ax, 0.3, 0.2, 12.6, 1.45, BLUE, lw=2.4)
    ax.text(0.55, 0.92, "Frozen\ndeployment rule", fontsize=14, weight="bold", color=BLUE,
            va="center", linespacing=1.1)
    params = [("$\\tau$", 0.9), ("$c\\tau$", 0.9), ("$k_{\\min}$", 1.05),
              ("$a_{\\min}$, $r_{\\max}$", 1.8), ("method, $w$", 1.9), ("$m$", 0.9),
              ("$n_{\\mathrm{mon}}$", 1.15)]
    x = 2.85
    for t, w in params:
        box(ax, x, 0.48, w, 0.88, PARAM, FILL[PARAM], lw=1.8, ls="--")
        ax.text(x + w / 2, 0.92, t, ha="center", va="center", fontsize=14)
        x += w + 0.15
    save(fig, "Fig3a_PhaseA_development_audit")


# --------------------------------------------------------------- Figure 3b
def fig3b():
    fig, ax = canvas(9.4, 13.0, 8.2)
    box(ax, 0.05, 1.65, 9.3, 11.3, "none", FILL[GREEN], lw=0, r=0.15, z=0)
    ax.text(0.2, 12.7, "PHASE B · Deployment gate", fontsize=15, weight="bold", color=GREEN,
            va="center")
    ax.text(9.2, 12.7, "for each unseen group $h$, before it goes live", ha="right",
            fontsize=11.5, style="italic", color=GREEN, va="center")

    def pbox(x, y, w, h, txt):
        w = max(w, 1.75)
        box(ax, x, y, w, h, PARAM, FILL[PARAM], lw=1.6, ls="--")
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=10.5, linespacing=1.4)

    def step(y, h, c, title, body):
        box(ax, 0.2, y, 4.5, h, c, lw=2.2)
        ax.text(2.45, y + h - 0.3, title, ha="center", va="center", fontsize=13,
                weight="bold", color=c)
        ax.text(2.45, y + (h - 0.55) / 2, body, ha="center", va="center", fontsize=11,
                linespacing=1.35)

    step(11.1, 1.1, GREEN, "B1  Minimum local sample",
         "Local labels available for $h$: $n_h\\geq k_{\\min}$?")
    pbox(4.95, 11.2, 1.55, 0.9, "$k_{\\min}=30$\nprovisional $\\geq 10$")
    line(ax, [4.7, 4.95], [11.65, 11.65]); arrow(ax, 6.7, 11.65, 6.95, 11.65)
    ax.text(6.72, 11.85, "no", fontsize=11, style="italic", color=GREY)
    box(ax, 6.95, 11.1, 2.3, 1.1, GREY, lw=2.0)
    ax.text(8.1, 11.9, "No $\\rightarrow$ hold", ha="center", fontsize=12.5, weight="bold",
            color=GREY, va="center")
    ax.text(8.1, 11.4, "$10\\leq n_h<k_{\\min}$: provisional\nuse, 'level not verified'",
            ha="center", fontsize=10, va="center")
    arrow(ax, 2.45, 11.1, 2.45, 10.75, GREEN)
    ax.text(2.55, 10.92, "yes", fontsize=11, style="italic", color=GREEN, va="center")
    step(9.35, 1.4, GREEN, "B2  Covariate and range flags",
         "Flag $h$ if AOA share $<a_{\\min}$ or $>r_{\\max}$ of\nprobe beyond the training target range.\nA flag forces calibration, never release.")
    pbox(4.95, 9.6, 1.55, 0.9, "$a_{\\min}=90\\%$\n$r_{\\max}=20\\%$")
    arrow(ax, 2.45, 9.35, 2.45, 9.0, GREEN)
    step(7.6, 1.4, GREEN, "B3  Local probe bias",
         "Probe $P_h$: $k$ most recent local labels,\nspread over projects, buildings, dates;\n$\\hat{b}_h$ = mean of $(\\hat{y}-y)/y$ on $P_h$.")
    pbox(4.95, 7.85, 1.55, 0.9, "$k=k_{\\min}$\ncheck $k_{\\mathrm{eff}}$ (Eq. 4)")
    arrow(ax, 2.45, 7.6, 2.45, 7.25, GREEN)
    ax.add_patch(Polygon([[0.65, 6.33], [2.45, 7.25], [4.25, 6.33], [2.45, 5.42]], closed=True,
                         ec=GREEN, fc="white", lw=2.2, zorder=2))
    ax.text(2.45, 6.55, "B4  Gate", ha="center", fontsize=13, weight="bold", color=GREEN,
            va="center", zorder=3)
    ax.text(2.45, 6.05, "$|\\hat{b}_h|$ vs. $c\\tau$, $\\tau$", ha="center", fontsize=11.5,
            va="center", zorder=3)
    pbox(4.95, 5.9, 1.55, 0.9, "$\\tau$ = 20%\n$c$ = 0.75")
    line(ax, [4.25, 4.95], [6.33, 6.33]); line(ax, [6.7, 6.8], [6.33, 6.33])
    line(ax, [6.8, 6.8], [5.45, 7.25])
    outs = [(7.25, GREEN, "Release", "$|\\hat{b}_h|\\leq c\\tau$, no flag"),
            (6.33, GOLD, "Release + watch", "$c\\tau<|\\hat{b}_h|\\leq\\tau$, no flag"),
            (5.45, RED, "Calibrate", "$|\\hat{b}_h|>\\tau$ or any flag")]
    for y, c, t, b in outs:
        arrow(ax, 6.8, y, 6.95, y, c if c != GREEN else GREY)
        box(ax, 6.95, y - 0.4, 2.3, 0.8, c, lw=2.0)
        ax.text(8.1, y + 0.16, t, ha="center", fontsize=12, weight="bold", color=c, va="center")
        ax.text(8.1, y - 0.18, b, ha="center", fontsize=10, va="center")
    step(3.85, 1.1, RED, "B5  Calibrate",
         "Apply the Phase-A method using $C_h=P_h$\n(no extra labels; $P_h$ cannot validate it).")
    pbox(4.95, 3.95, 1.55, 0.9, "method from A3\n$w$ = 10")
    line(ax, [8.1, 8.1, 6.7], [5.05, 4.4, 4.4], RED); arrow(ax, 4.95, 4.4, 4.7, 4.4, RED)
    arrow(ax, 2.45, 3.85, 2.45, 3.55, RED)
    step(2.45, 1.1, RED, "B6  Independent validation",
         "Next $m$ new labels $V_h$ ($V_h\\cap P_h=\\varnothing$):\n$|\\hat{b}_V|\\leq\\tau$?")
    pbox(4.95, 2.55, 1.55, 0.9, "$m$ = 10")
    line(ax, [0.2, 0.1, 0.1], [3.0, 3.0, 4.4], RED, 1.6, "--")
    arrow(ax, 0.1, 4.4, 0.2, 4.4, RED, 1.6)
    ax.text(0.14, 3.45, "no", fontsize=11, style="italic", color=RED)
    arrow(ax, 2.45, 2.45, 2.45, 1.4, GREEN)
    ax.text(2.55, 1.9, "yes $\\rightarrow$ release", fontsize=11.5, style="italic", color=GREEN,
            va="center")
    line(ax, [9.25, 9.33, 9.33], [7.25, 7.25, 6.33], GREEN, 1.6)
    line(ax, [9.25, 9.33], [6.33, 6.33], GOLD, 1.6)
    arrow(ax, 9.33, 6.33, 9.33, 1.4, GOLD, 1.6)
    box(ax, 0.2, 0.05, 9.0, 1.35, TEAL, lw=2.2)
    ax.text(0.4, 1.12, "B7  Continuous monitoring (all released groups)", fontsize=13,
            weight="bold", color=TEAL, va="center")
    ax.text(0.4, 0.52, "Rolling bias every $n_{\\mathrm{mon}}$ new sales or quarterly; "
            "$|\\hat{b}_{\\mathrm{roll}}|>\\tau\\rightarrow$ recalibrate (B5).\n"
            "Persistent or structural error (low within-group rank correlation)\n"
            "$\\rightarrow$ new model version (return to Phase A).", fontsize=10.5,
            va="center", linespacing=1.35)
    pbox(6.9, 0.95, 2.15, 0.38, "$n_{\\mathrm{mon}}$ = 30 / quarter")
    save(fig, "Fig3b_PhaseB_deployment_gate")


if __name__ == "__main__":
    fig1(); fig2(); fig3a(); fig3b()
