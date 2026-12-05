"""Figures 1-7 of the paper, saved as PNG, TIFF (600 dpi, LZW) and EPS."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from PIL import Image
from . import config as C
from .model import Model

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def _tint(hex_color, alpha):
    """Opaque colour equivalent to hex_color at the given alpha on white (EPS has no transparency)."""
    c = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(1 - alpha * (1 - c))


def _save(fig, name):
    C.FIGURES_DIR.mkdir(exist_ok=True); fig.tight_layout()
    for ext in C.FIGURE_FORMATS:
        path = C.FIGURES_DIR / f"{name}.{ext}"
        if ext == "tiff":
            fig.savefig(path.with_suffix(".tmp.png"), dpi=600, bbox_inches="tight")
            Image.open(path.with_suffix(".tmp.png")).convert("RGB").save(path, compression="tiff_lzw", dpi=(600, 600))
            path.with_suffix(".tmp.png").unlink()
        else:
            fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig1_prices(daily, Sl, Su, end="2023-06-30"):
    d = daily[:end]; fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ax.axvspan(pd.Timestamp(C.EVALUATION_START), d.index[-1], color=_tint(INK2, 0.15), lw=0)
    ax.plot(d.index, d.values.clip(min=1), color=BLUE, lw=0.8)
    for v, lab in [(Su, f"$S_u$ = {Su:.2f}"), (Sl, f"$S_l$ = {Sl:.2f}")]:
        ax.axhline(v, color=INK2, ls="--", lw=0.9); ax.text(d.index[0], v * 1.08, lab, color=INK2, fontsize=8)
    ax.set_yscale("log"); ax.set_ylim(10, 2500); ax.set_ylabel("Daily price (AUD/MWh, log scale)")
    ax.text(pd.Timestamp("2020-01-01"), 1900, "Estimation period", ha="center", color=INK2, fontsize=8.5)
    ax.text(pd.Timestamp("2022-10-01"), 1900, "Evaluation period", ha="center", color=INK2, fontsize=8.5)
    _save(fig, "fig1_prices")


def fig2_fit(est, cal, sims):
    p, acf0 = cal["params"], cal["acf"]
    h = np.arange(1, len(acf0["acf"])); vL, vX = p.sL ** 2 / (2 * p.kL), p.sX ** 2 / (2 * p.kX)
    model_acf = (vL * np.exp(-p.kL * h) + vX * np.exp(-p.kX * h)) / (vL + vX)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.8))
    a1.plot(h, acf0["acf"][1:], "o", ms=2.2, color=INK2, label="Empirical (jump-filtered)")
    a1.plot(h, model_acf, color=BLUE, lw=2, label="Two-factor model")
    a1.set_ylim(0, 1); a1.set_xlabel("Lag (days)"); a1.set_ylabel("Autocorrelation"); a1.set_title("(a) Autocorrelation", loc="left", fontsize=9)
    a1.legend(fontsize=7.5)
    bins = np.logspace(np.log10(10), np.log10(2100), 50)
    a2.hist(sims.ravel(), bins=bins, density=True, histtype="step", color=BLUE, lw=2, label="Model (300 replications)")
    a2.hist(est.values, bins=bins, density=True, histtype="step", color=INK, lw=1, label="Empirical 2018–2021")
    a2.set_xscale("log"); a2.set_yscale("log"); a2.set_xlabel("Daily price (AUD/MWh)"); a2.set_ylabel("Density (log scale)")
    a2.set_title("(b) Price distribution", loc="left", fontsize=9); a2.legend(fontsize=7.5, loc="lower left")
    _save(fig, "fig2_fit")


def fig3_balanced(cal, b, val):
    m = Model(cal["params"], b["fs"]); r = C.R_ANNUAL
    grid = np.linspace(20, 85, 27); VF = [m.value(b["state"], l, b["Su"], b["taus"], r)["VF"] for l in grid]
    VC = val["table"].loc["Calibrated model", "VC"]; VF0 = val["table"].loc["Calibrated model", "VF"]; S = val["Sl_star"]
    fig, ax = plt.subplots(figsize=(6.5, 2.9))
    ax.plot(grid, VF, color=ORANGE, lw=2, label=r"Supplier's protection $V^F(S_l)$")
    ax.axhline(VC, color=BLUE, lw=2, label=f"Buyer's protection $V^C$ = {VC:.2f}")
    ax.plot([b["Sl"]], [VF0], "o", color=ORANGE, ms=7, mec="white"); ax.plot([S], [VC], "o", color=INK, ms=7, mec="white")
    ax.annotate(f"Percentile rule\n$S_l$ = {b['Sl']:.2f}, $V^F$ = {VF0:.2f}", (b["Sl"], VF0), (24, 6.5), fontsize=8,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.annotate(f"Balanced bound\n$S_l^*$ = {S:.2f}", (S, VC), (64, 1.2), fontsize=8, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlabel("Lower bound $S_l$ (AUD/MWh)"); ax.set_ylabel("AUD/MWh"); ax.set_ylim(0, None); ax.legend(loc="upper left")
    _save(fig, "fig3_balanced")


def fig4_settlement(A, Ab, Ab_bal):
    bins = np.linspace(35, 140, 90); cva = lambda x: x[x >= np.quantile(x, .95)].mean()
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.hist(A, bins=bins, density=True, histtype="step", color=INK2, lw=1.4, label=f"Unbounded $A_T$ (CVaR$_{{95}}$ = {cva(A):.2f})")
    ax.hist(Ab, bins=bins, density=True, histtype="step", color=BLUE, lw=2, label=rf"Conventional bounds (CVaR$_{{95}}$ = {cva(Ab):.2f})")
    h = ax.hist(Ab_bal, bins=bins, density=True, histtype="step", color=ORANGE, lw=2, label=rf"Balanced bounds (CVaR$_{{95}}$ = {cva(Ab_bal):.2f})")
    ax.axvline(cva(A), color=INK2, ls="--", lw=1); ax.axvline(cva(Ab), color=BLUE, ls="--", lw=1)
    ax.set_xlabel("90-day settlement price (AUD/MWh)"); ax.set_ylabel("Density"); ax.set_ylim(0, 1.08 * h[0].max())
    ax.legend(loc="upper right"); _save(fig, "fig4_settlement")


def fig5_sensitivity(sens):
    base = sens.loc["Baseline", "Sl_star"]; rows = sens.drop("Baseline")
    fig, ax = plt.subplots(figsize=(6.5, 3.0)); y = np.arange(len(rows))[::-1]
    for yi, (name, r) in zip(y, rows.iterrows()):
        dv = r["Sl_star"] - base; ax.barh(yi, dv, left=base, height=0.6, color=BLUE if dv >= 0 else ORANGE)
        ax.text(r["Sl_star"] + (0.15 if dv >= 0 else -0.15), yi, f"{r['Sl_star']:.2f}", va="center", ha="left" if dv >= 0 else "right", fontsize=8)
    ax.axvline(base, color=INK, lw=1); ax.set_yticks(y); ax.set_yticklabels(rows.index, fontsize=8)
    ax.set_xlabel(f"Balanced lower bound $S_l^*$ (AUD/MWh); baseline = {base:.2f}"); ax.grid(axis="y", visible=False)
    ax.set_xlim(rows["Sl_star"].min() - 2.5, rows["Sl_star"].max() + 2.3); _save(fig, "fig5_sensitivity")


def fig6_out_of_sample(bt, Su):
    t = pd.to_datetime(bt["start"]); fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.fill_between(t, bt["model_lo"], bt["model_hi"], color=_tint(BLUE, 0.18), lw=0, label="Calibrated model: 90% interval")
    ax.plot(t, bt["model_V"], color=BLUE, lw=2, label="Calibrated model: forecast")
    ax.plot(t, bt["gbm_V"], color=ORANGE, lw=2, label="GBM: forecast")
    ax.plot(t, bt["real_V"], "o-", color=INK, lw=1, ms=3, label="Realised bounded settlement")
    ax.axhline(Su, color=INK2, ls="--", lw=0.9); ax.text(t.iloc[0], Su + 1.5, f"$S_u$ = {Su:.2f}", color=INK2, fontsize=8)
    ax.set_ylabel("AUD/MWh"); ax.set_xlabel("Contract start date (90-day contracts)")
    ax.legend(fontsize=7.5, loc="lower right", ncol=2); ax.set_ylim(30, 140); _save(fig, "fig6_out_of_sample")


def fig7_second_evaluation(bt, Su, Sl):
    t = pd.to_datetime(bt["start"]); fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.fill_between(t, bt["model_lo"], bt["model_hi"], color=_tint(BLUE, 0.18), lw=0, label="Calibrated model: 90% interval")
    ax.plot(t, bt["model_V"], color=BLUE, lw=2, label="Calibrated model: forecast")
    ax.plot(t, bt["real_V"], "o-", color=INK, lw=1, ms=3, label="Realised bounded settlement")
    ax.axhline(Sl, color=INK2, ls="--", lw=0.9); ax.text(t.iloc[0], Sl + 2, f"$S_l$ = {Sl:.2f}", color=INK2, fontsize=8)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7))); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_ylabel("AUD/MWh"); ax.set_xlabel("Contract start date (90-day contracts)")
    ax.legend(fontsize=7.5, loc="upper left"); ax.set_ylim(20, 1.32 * bt["model_hi"].max()); _save(fig, "fig7_second_evaluation")
