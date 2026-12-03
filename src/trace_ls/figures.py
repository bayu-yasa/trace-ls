"""Figures generated only from ledger-registered output tables."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402

# Categorical order and sequential ramp (validated reference palette)
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FAMILY_COLOR = {"SAW": CAT[0], "TOPSIS": CAT[1], "PROM": CAT[2], "LR": CAT[6], "LRS": CAT[4],
                "B0": INK2, "ENS": CAT[3]}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 300, "figure.dpi": 150,
    "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})


def _family(model: str) -> str:
    if model.startswith("B0"):
        return "B0"
    if model == "LR-S":
        return "LRS"
    if model == "LR":
        return "LR"
    if model.startswith("ENS"):
        return "ENS"
    return model.split("-")[0]


def _raster(x, y, v, cell):
    ix = np.rint((x - x.min()) / cell).astype(int)
    iy = np.rint((y - y.min()) / cell).astype(int)
    a = np.full((iy.max() + 1, ix.max() + 1), np.nan)
    a[iy, ix] = v
    ext = [(x.min() - cell / 2) / 1000, (x.max() + cell / 2) / 1000,
           (y.min() - cell / 2) / 1000, (y.max() + cell / 2) / 1000]
    return a, ext


def _map(ax, cm, v, cell, cmap=SEQ, vmin=0, vmax=1, title=""):
    a, ext = _raster(cm["x_m"].to_numpy(), cm["y_m"].to_numpy(), np.asarray(v, float), cell)
    im = ax.imshow(a, origin="lower", extent=ext, cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation="nearest")
    ax.set_title(title, loc="left", color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_aspect("equal")
    return im


def _save(fig, out: Path, name: str) -> list:
    files = []
    for ext in ("png", "pdf"):
        f = out / f"{name}.{ext}"
        kw = {"metadata": {"CreationDate": None}} if ext == "pdf" else {"metadata": {"Software": None}}
        fig.savefig(f, bbox_inches="tight", **kw)
        files.append(f)
    plt.close(fig)
    return files


def fig_inventory(out: Path, cfg: dict) -> list:
    cm = pd.read_csv(out / "criteria_matrix.csv")
    ev = pd.read_csv(out / "events.csv")
    lk = pd.read_csv(out / "inventory_lineage_links.csv") if (out / "inventory_lineage_links.csv").stat().st_size > 1 else pd.DataFrame()
    cell = cfg["grid"]["cell_size_m"]
    fig = plt.figure(figsize=(7.2, 3.4))
    ax = fig.add_axes([0.0, 0.05, 0.58, 0.88])
    gray = LinearSegmentedColormap.from_list("g", ["#f4f3f0", "#a9a8a3"])
    _map(ax, cm, cm["slope"], cell, cmap=gray, vmin=0, vmax=np.nanpercentile(cm["slope"], 99),
         title="(a) Events and reported positional-accuracy radii (slope in grey)")
    th = np.linspace(0, 2 * np.pi, 60)
    for _, r in ev.iterrows():
        rk = r["accuracy_km"]
        ax.plot(r["x_m"] / 1000 + rk * np.cos(th), r["y_m"] / 1000 + rk * np.sin(th),
                lw=0.4, color=CAT[0], alpha=0.35)
    ax.scatter(ev["x_m"] / 1000, ev["y_m"] / 1000, s=6, color=CAT[1], edgecolor="white",
               linewidth=0.3, zorder=3, label="Retained event")
    pad = 0.02 * (cm["x_m"].max() - cm["x_m"].min()) / 1000
    ax.set_xlim(cm["x_m"].min() / 1000 - pad, cm["x_m"].max() / 1000 + pad)
    ax.set_ylim(cm["y_m"].min() / 1000 - pad, cm["y_m"].max() / 1000 + pad)
    ax.plot([], [], color=CAT[0], lw=0.8, label="Accuracy radius")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False)
    bx = fig.add_axes([0.66, 0.58, 0.32, 0.32])
    edges = [0, 1, 2, 5, 10, 25, 50, np.inf]
    labels = ["\u22641", "1\u20132", "2\u20135", "5\u201310", "10\u201325", "25\u201350", ">50"]
    vc = pd.cut(ev["accuracy_km"], edges, labels=labels, right=True).value_counts().reindex(labels)
    bx.bar(labels, vc.fillna(0).to_numpy(), color=CAT[0], width=0.7)
    bx.tick_params(axis="x", labelsize=6.5)
    bx.set_title("(b) Accuracy radius (km)", loc="left")
    bx.set_ylabel("Events")
    bx.grid(axis="y", color=GRID, lw=0.5)
    bx.set_axisbelow(True)
    cx = fig.add_axes([0.66, 0.1, 0.32, 0.32])
    if len(lk):
        dc = lk["date_offset_days"].value_counts().sort_index()
        cx.bar([f"{k:+g}" for k in dc.index], dc.values, color=CAT[2], width=0.6)
    cx.set_title("(c) Lineage date offset (days)", loc="left")
    cx.set_ylabel("Linked pairs")
    cx.grid(axis="y", color=GRID, lw=0.5)
    cx.set_axisbelow(True)
    return _save(fig, out, "fig3_inventory_audit")


def fig_maps(out: Path, cfg: dict) -> list:
    cm = pd.read_csv(out / "criteria_matrix.csv", usecols=["cell_id", "x_m", "y_m"])
    mp = pd.read_csv(out / "susceptibility_maps.csv")
    cell = cfg["grid"]["cell_size_m"]
    pref = ["PROM-exp", "LR-B", "LR", "ENS-2"]
    show = [m for m in pref if m in mp.columns]
    show += [m for m in ["SAW-exp", "TOPSIS-exp"] if m in mp.columns][:4 - len(show)]
    fig = plt.figure(figsize=(7.2, 5.0))
    for k, m in enumerate(show):
        ax = fig.add_axes([0.0 + (k % 2) * 0.31, 0.52 - (k // 2) * 0.47, 0.30, 0.42])
        im = _map(ax, cm, mp[m], cell, title=f"({'abcd'[k]}) {m}")
    cax = fig.add_axes([0.08, 0.035, 0.46, 0.02])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Susceptibility percentile (province-wide)")
    cb.outline.set_visible(False)
    models = [c for c in mp.columns if c not in ("cell_id",)]
    rng = np.random.default_rng(0)
    sub = mp.iloc[rng.choice(len(mp), min(20000, len(mp)), replace=False)][models]
    rho = sub.rank().corr().to_numpy()
    hx = fig.add_axes([0.745, 0.22, 0.22, 0.66])
    hm = hx.imshow(rho, cmap=SEQ, vmin=max(0, np.nanmin(rho)), vmax=1)
    hx.set_xticks(range(len(models)))
    hx.set_yticks(range(len(models)))
    hx.set_xticklabels(models, rotation=90, fontsize=5)
    hx.set_yticklabels(models, fontsize=5)
    hx.set_title("(e) Spearman rank agreement", loc="left")
    cb2 = fig.colorbar(hm, ax=hx, fraction=0.046, pad=0.02)
    cb2.outline.set_visible(False)
    return _save(fig, out, "fig4_susceptibility_maps")


def fig_validation(out: Path, cfg: dict) -> list:
    vs = pd.read_csv(out / "validation_summary.csv")
    st = pd.read_csv(out / "validation_accuracy_strata.csv")
    tg = "auc_TG_P2_mean" in vs.columns
    key = "auc_TG_P2_mean" if tg else "auc_P2_mean"
    vs = vs.sort_values(key)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 4.0), gridspec_kw={"width_ratios": [1.2, 1]})
    yy = np.arange(len(vs))
    for i, (_, r) in enumerate(vs.iterrows()):
        c = FAMILY_COLOR[_family(r["model"])]
        if tg:
            a.plot([r["auc_P2_mean"], r["auc_TG_P2_mean"]], [i, i], color=GRID, lw=1.2, zorder=1)
            a.plot([r["auc_TG_2s_lo"], r["auc_TG_2s_hi"]], [i, i], color=c, lw=2, alpha=0.45,
                   solid_capstyle="round", zorder=2)
            a.plot(r["auc_TG_P2_mean"], i, "o", color=c, ms=5, mec="white", mew=0.6, zorder=3)
            a.plot(r["auc_P2_mean"], i, "o", mfc="white", mec=c, ms=4.5, mew=1.0, zorder=3)
        else:
            a.plot([r["auc_P2_lo"], r["auc_P2_hi"]], [i, i], color=c, lw=2, solid_capstyle="round")
            a.plot(r["auc_P2_mean"], i, "o", color=c, ms=5, mec="white", mew=0.6)
            a.plot(r["auc_P1"], i, "D", mfc="none", mec=INK, ms=4, mew=0.7)
    a.set_yticks(yy)
    a.set_yticklabels(vs["model"])
    a.axvline(0.5, color=INK2, lw=0.6, ls=":")
    a.set_xlabel("Area-based AUC (P2, relocated events)")
    a.set_title("(a) Uniform (open) vs target-group (filled) background" if tg else
                "(a) P1 point (open) vs P2 positional MC (95% interval)", loc="left")
    a.grid(axis="x", color=GRID, lw=0.5)
    a.set_axisbelow(True)
    main = [m for m in ["B0-proposal", "SAW-exp", "PROM-exp", "LR", "LR-B", "PROM-lrb"] if m in set(st["model"])]
    col = "auc_TG_P1" if "auc_TG_P1" in st.columns else "auc_P1"
    strata = list(dict.fromkeys(st["stratum"]))
    mk = {"LR-B": "s", "PROM-lrb": "^"}
    lc = {"B0-proposal": INK2, "SAW-exp": CAT[0], "PROM-exp": CAT[2], "LR": CAT[6], "LR-B": CAT[1],
          "PROM-lrb": CAT[5]}
    for m in main:
        d = st[st["model"] == m].set_index("stratum").reindex(strata)
        b.plot(range(len(strata)), d[col], "-" + mk.get(m, "o"), lw=1.3, ms=4,
               color=lc.get(m, FAMILY_COLOR[_family(m)]), label=m, alpha=0.95)
    ns = st.drop_duplicates("stratum").set_index("stratum").reindex(strata)["n_events"]
    b.set_xticks(range(len(strata)))
    lab = [str(s).replace("<=", "\u2264") for s in strata]
    b.set_xticklabels([f"{s}\n(n={int(n)})" for s, n in zip(lab, ns)], fontsize=6.5)
    b.axhline(0.5, color=INK2, lw=0.6, ls=":")
    b.set_ylabel("Target-group AUC (P1)" if col == "auc_TG_P1" else "Area-based AUC (P1)")
    b.set_title("(b) By reported accuracy radius", loc="left")
    b.grid(axis="y", color=GRID, lw=0.5)
    b.set_axisbelow(True)
    b.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    return _save(fig, out, "fig5_validation_positional")


def fig_sensitivity_priority(out: Path, cfg: dict) -> list:
    cm = pd.read_csv(out / "criteria_matrix.csv", usecols=["cell_id", "x_m", "y_m", "adm2_code"])
    sc = pd.read_csv(out / "sensitivity_cells.csv")
    pr = pd.read_csv(out / "priority_units.csv")
    su = pd.read_csv(out / "sensitivity_unit_ranks.csv")
    cell = cfg["grid"]["cell_size_m"]
    kap = cfg["sensitivity"].get("unit_kappa", cfg["sensitivity"]["kappas"][-1])
    col = f"PROM_k{kap}_p_top"
    fig = plt.figure(figsize=(7.2, 5.6))
    a = fig.add_axes([0.0, 0.52, 0.48, 0.44])
    im = _map(a, cm, sc[col], cell, title=f"(a) P(top 20%), PROMETHEE II, \u03ba = {kap}")
    ca = fig.add_axes([0.06, 0.50, 0.36, 0.015])
    cb = fig.colorbar(im, cax=ca, orientation="horizontal")
    cb.outline.set_visible(False)
    b = fig.add_axes([0.52, 0.52, 0.46, 0.44])
    cls_map = dict(zip(pr["unit"], pr["priority_class"]))
    code = cm["adm2_code"].map(cls_map).map({"Low": 0, "Medium": 1, "High": 2})
    ordinal = ListedColormap([BLUE[1], BLUE[3], BLUE[6]])
    _map(b, cm, code, cell, cmap=ordinal, vmin=-0.5, vmax=2.5, title="(b) Regency/city priority class")
    for k, lab in enumerate(["Low", "Medium", "High"]):
        b.scatter([], [], marker="s", s=30, color=ordinal(k), label=lab)
    b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3)
    c = fig.add_axes([0.08, 0.06, 0.40, 0.36])
    d = su.merge(pr[["unit", "unit_name", "rank"]], on="unit").sort_values("rank")
    yy = np.arange(len(d))[::-1]
    c.hlines(yy, d["rank_p2_5"], d["rank_p97_5"], color=CAT[0], lw=2)
    c.plot(d["rank"], yy, "o", color=CAT[1], ms=4, mec="white", mew=0.5, label="Point estimate")
    c.plot([], [], color=CAT[0], lw=2, label="95% interval (weights)")
    c.set_yticks(yy)
    c.set_yticklabels(d["unit_name"], fontsize=5.5)
    c.set_xlabel("Priority rank (1 = highest)")
    c.set_title("(c) Rank uncertainty", loc="left")
    c.grid(axis="x", color=GRID, lw=0.5)
    c.legend(frameon=False, loc="upper right", fontsize=6)
    e = fig.add_axes([0.62, 0.06, 0.36, 0.36])
    if "recorded_events" in pr.columns and pr["recorded_events"].notna().sum() >= 3:
        dd = pr.dropna(subset=["recorded_events"])
        dens = dd["recorded_events"] / dd["area_km2"] * 1000
        sc_col = "priority_score" if "priority_score" in dd else "consensus"
        e.scatter(dd[sc_col], dens, s=18, color=CAT[0], edgecolor="white", linewidth=0.5)
        if (dens > 0).all() and dens.max() / max(dens.min(), 1e-9) > 20:
            e.set_yscale("log")
        e.set_xlabel("Priority score (PROMETHEE II, percentile)")
        e.set_ylabel("Recorded events per 1000 km$^2$")
        ext = json.loads((out / "priority_external_check.json").read_text(encoding="utf-8"))["external_check"]
        if "spearman_density" in ext:
            e.set_title(f"(d) External check (Spearman \u03c1 = {ext['spearman_density']:.2f})", loc="left")
        e.grid(color=GRID, lw=0.5)
    else:
        e.text(0.5, 0.5, "No independent counts supplied", ha="center", va="center", color=INK2)
        e.set_axis_off()
    return _save(fig, out, "fig6_sensitivity_priority")


def fig_simulation(out: Path, cfg: dict) -> list:
    """Known-truth experiment: protocol fidelity and LR coefficient drift."""
    sd = out / "simulation"
    if not (sd / "sim_ranking_fidelity.csv").exists():
        return []
    fid = pd.read_csv(sd / "sim_ranking_fidelity.csv")
    co = pd.read_csv(sd / "sim_lr_coefficients_summary.csv")
    scen = ["exact, no reporting bias", "catalogue radii, no reporting bias",
            "exact, reporting bias", "catalogue radii, reporting bias"]
    short = ["Exact\nunbiased", "Radii\nunbiased", "Exact\nbiased", "Radii\nbiased"]
    prot = [("rho_P1", "P1 reported points"), ("rho_P2", "P2 relocation"),
            ("rho_P1_le1km", "P1, radius \u2264 1 km"), ("rho_TG_P1", "Target-group, P1"),
            ("rho_TG_P2", "Target-group, P2")]
    cols = [CAT[0], CAT[4], CAT[3], CAT[2], CAT[5]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.25, 1]})
    rows = fid[fid["model_a"] == "all maps"].set_index("scenario").reindex(scen)
    w = 0.16
    for k, ((c, lab), col) in enumerate(zip(prot, cols)):
        a.bar(np.arange(4) + (k - 2) * w, rows[c], width=w, color=col, label=lab)
    a.axhline(0, color=INK2, lw=0.6)
    a.set_xticks(range(4))
    a.set_xticklabels(short, fontsize=6.5)
    a.set_ylim(-1, 1)
    a.set_ylabel("Spearman \u03c1 with true AUC")
    a.set_title("(a) Does the protocol rank maps as the truth does?", loc="left")
    a.grid(axis="y", color=GRID, lw=0.5)
    a.set_axisbelow(True)
    a.legend(frameon=False, ncol=2, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    # panel (b): the criterion whose sign uniform-background LR reverses most often in the
    # realistic scenario, i.e. the criterion most confounded with reporting effort
    real = co[(co["scenario"] == scen[-1]) & (co["model"] == "LR") & (co["true"] != 0)]
    crit = str(real.sort_values("p_wrong_sign").iloc[-1]["criterion"]) if len(real) else "slope"
    names = {"slope": "Slope", "landcover": "Land-cover", "rain_map": "Rainfall", "material": "Lithology",
             "rain_r3max": "3-day rainfall", "dist_river": "Distance-to-stream"}
    d = co[co["criterion"] == crit]
    true = float(d["true"].iloc[0])
    for k, (m, col) in enumerate(zip(["LR", "LR-TG", "LR-B"], [CAT[6], CAT[1], CAT[2]])):
        e = d[d["model"] == m].set_index("scenario").reindex(scen)
        xx = np.arange(4) + (k - 1) * 0.22
        b.errorbar(xx, e["mean"], yerr=[e["mean"] - e["lo"], e["hi"] - e["mean"]], fmt="o", ms=4,
                   color=col, lw=1.2, capsize=0, label=m)
    b.axhline(true, color=INK, lw=0.8, ls="--")
    b.text(3.45, true, " true", va="center", fontsize=6.5, color=INK)
    b.axhline(0, color=INK2, lw=0.6, ls=":")
    b.set_xticks(range(4))
    b.set_xticklabels(short, fontsize=6.5)
    b.set_ylabel(f"Standardised {names.get(crit, crit).lower()} coefficient")
    b.set_title(f"(b) {names.get(crit, crit)} effect under LR variants", loc="left")
    b.grid(axis="y", color=GRID, lw=0.5)
    b.set_axisbelow(True)
    b.legend(frameon=False, ncol=3, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    return _save(fig, out, "fig8_known_truth_experiment")


def fig_effort(out: Path, cfg: dict) -> list:
    """Attribution of the population gradient, effort sweep and independent-record agreement."""
    ed = out / "effort"
    if not (ed / "attribution_share.json").exists():
        return []
    A = json.loads((ed / "attribution_share.json").read_text(encoding="utf-8"))
    pc = pd.read_csv(ed / "attribution_predicted_counts.csv")
    cal = pd.DataFrame(A["calibration_curve"])
    sw = pd.read_csv(ed / "share_sweep_pairs.csv")
    ag = pd.read_csv(ed / "external_agreement.csv")
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.0))
    a, b, c, d = axs.ravel()
    lim = [pc[["log_D", "s0", "s_hat", "s1"]].min().min() - 0.3, pc[["log_D", "s0", "s_hat", "s1"]].max().max() + 0.3]
    for col, lab, colr, mk in (("s0", "s = 0", CAT[1], "s"), ("s1", "s = 1", CAT[6], "^"),
                               ("s_hat", f"s = {A['s_hat_raw']:.2f}", CAT[2], "o")):
        a.plot(pc[col], pc["log_D"], mk, color=colr, ms=4, mec="white", mew=0.4, alpha=0.9,
               label=f"{lab} (R$^2$ = {A['r2_log_' + col]:.2f})")
    a.plot(lim, lim, color=INK2, lw=0.6, ls=":")
    a.set_xlim(lim)
    a.set_ylim(lim)
    a.set_xlabel("Predicted log records (catalogue model, share s)")
    a.set_ylabel("Observed log village records")
    a.set_title("(a) Independent records per regency", loc="left")
    a.legend(frameon=False, fontsize=6.3, loc="upper left")
    a.grid(color=GRID, lw=0.5)
    b.errorbar(cal["s_true"], cal["s_hat_mean"], yerr=[cal["s_hat_mean"] - cal["s_hat_lo"],
                                                       cal["s_hat_hi"] - cal["s_hat_mean"]],
               fmt="o-", color=CAT[0], ms=4, lw=1.2, capsize=0, label="Simulated (mean, 95% range)")
    b.plot([0, 1], [0, 1], color=INK2, lw=0.6, ls=":")
    b.axhline(A["s_hat_raw"], color=CAT[1], lw=0.9, ls="--")
    b.axvline(A["s_calibrated"], color=CAT[1], lw=0.9, ls="--")
    lo, hi = A.get("ci_bootstrap_calibrated") or A["ci_profile_calibrated"]
    b.axvspan(lo, hi, color=CAT[1], alpha=0.12, lw=0)
    b.text(A["s_calibrated"], b.get_ylim()[1] - 0.05, f" calibrated s = {A['s_calibrated']:.2f}",
           color=CAT[1], fontsize=6.3, va="top")
    if A.get("em_corrected"):
        em = A["em_corrected"]
        y0 = b.get_ylim()[0] + 0.12 * (b.get_ylim()[1] - b.get_ylim()[0])
        b.errorbar([em["s_hat"]], [y0], xerr=[[em["s_hat"] - em["ci_profile"][0]], [em["ci_profile"][1] - em["s_hat"]]],
                   fmt="D", color=CAT[5], ms=4.5, lw=1.1, capsize=0,
                   label=f"EM-corrected estimate {em['s_hat']:.2f} (profile 95% CI)")
    b.set_xlabel("True reporting share s")
    b.set_ylabel("Estimated share")
    b.set_title("(b) Calibration of the estimator", loc="left")
    b.legend(frameon=False, fontsize=6.3, loc="upper left")
    b.grid(color=GRID, lw=0.5)
    pairs = [("LR-B", "LR", CAT[6]), ("PROM-exp", "LR", CAT[2]), ("ENS-2", "LR", CAT[3]),
             ("PROM-exp", "LR-B", CAT[4])]
    for ma, mb, colr in pairs:
        g = sw[(sw["model_a"] == ma) & (sw["model_b"] == mb)].sort_values("s")
        if g.empty:
            continue
        c.fill_between(g["s"], g["delta_lo"], g["delta_hi"], color=colr, alpha=0.15, lw=0)
        c.plot(g["s"], g["delta_mean"], "-", color=colr, lw=1.4, label=f"{ma} \u2212 {mb}")
    c.axhline(0, color=INK2, lw=0.6)
    c.axvspan(lo, hi, color=CAT[1], alpha=0.10, lw=0)
    c.axvline(A["s_used"], color=CAT[1], lw=0.9, ls="--")
    c.set_xlabel("Share s of the population gradient treated as reporting effort")
    c.set_ylabel("Paired AUC difference (P2)")
    c.set_title("(c) Effort-adjusted validation", loc="left")
    c.legend(frameon=False, fontsize=6.3, loc="upper left")
    c.grid(color=GRID, lw=0.5)
    for _, r in ag.iterrows():
        colr = FAMILY_COLOR.get(_family(r["model"]), INK2)
        d.plot(r["auc_TG_P2_mean"], r["partial_r_log_density"], "o", color=colr, ms=5, mec="white", mew=0.5)
        d.plot(r["auc_P2_mean"], r["partial_r_log_density"], "o", mfc="white", mec=colr, ms=4.2, mew=0.9)
    ea = A["external_agreement"]["agreement_spearman_across_configurations"]["partial_r_log_density"]
    d.set_xlabel("AUC: target-group (filled) or conventional (open)")
    d.set_ylabel("Partial r with independent records")
    d.set_title(f"(d) Agreement: \u03c1 = {ea['target_group']:.2f} (TG), {ea['conventional']:.2f} (conv.)",
                loc="left")
    d.grid(color=GRID, lw=0.5)
    fig.tight_layout()
    return _save(fig, out, "fig9_reporting_effort")


def fig_misspecified(out: Path, cfg: dict) -> list:
    md = out / "misspecified"
    if not (md / "misspec_fidelity.csv").exists():
        return []
    f = pd.read_csv(md / "misspec_fidelity.csv")
    prot = [("CONV", "Conventional", CAT[1]), ("TG1", "Target-group (exponent 1)", CAT[0]),
            ("TGs", "Effort-adjusted (estimated share)", CAT[2])]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.4, 1]})
    xx = np.arange(len(f))
    w = 0.26
    for k, (p, lab, colr) in enumerate(prot):
        a.bar(xx + (k - 1) * w, f[f"rho_{p}"], width=w, color=colr, label=lab)
    a.axhline(0, color=INK2, lw=0.6)
    a.set_xticks(xx)
    a.set_xticklabels(f["dgp"])
    a.set_ylim(-1, 1)
    a.set_ylabel("Spearman \u03c1 with true AUC")
    a.set_title("(a) Ranking fidelity by data-generating process", loc="left")
    a.grid(axis="y", color=GRID, lw=0.5)
    a.set_axisbelow(True)
    a.legend(frameon=False, ncol=3, fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ok = f["s_true"].notna()
    g = f[ok].copy()
    jit = {}
    for st, grp in g.groupby("s_true"):
        for k, d in enumerate(grp["dgp"]):
            jit[d] = (k - (len(grp) - 1) / 2) * 0.06
    g["x"] = g["s_true"] + g["dgp"].map(jit)
    for _, r in g.iterrows():
        colr = CAT[1] if r["dgp"] == "G6" else CAT[0]
        b.errorbar([r["x"]], [r["s_hat_mean"]], yerr=[[r["s_hat_mean"] - r["s_hat_lo"]], [r["s_hat_hi"] - r["s_hat_mean"]]],
                   fmt="o", color=colr, ms=4, lw=1.1, capsize=0)
        b.annotate(r["dgp"], (r["x"], r["s_hat_mean"]), textcoords="offset points", xytext=(4, -9), fontsize=6.3,
                   ha="left", color=colr)
    b.plot([0, 1], [0, 1], color=INK2, lw=0.6, ls=":")
    b.set_xlabel("True reporting share")
    b.set_ylabel("Calibrated estimate (mean, 95% range)")
    b.set_title("(b) Share recovered from village records", loc="left")
    b.grid(color=GRID, lw=0.5)
    fig.tight_layout()
    return _save(fig, out, "fig10_misspecified_truth")


def fig_cv_design(out: Path, cfg: dict) -> list:
    dd = out / "cv_design"
    if not (dd / "cv_design_summary.csv").exists():
        return []
    S = pd.read_csv(dd / "cv_design_summary.csv")
    schemes = list(dict.fromkeys(S["scheme"]))
    base = S[S["scheme"] == schemes[0]].sort_values("auc_TG_P2_mean")
    order = list(base["model"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 4.2), sharey=True)
    mk = ["o", "s", "^", "v", "D", "P"]
    for k, sc in enumerate(schemes):
        g = S[S["scheme"] == sc].set_index("model").reindex(order)
        yy = np.arange(len(order)) + (k - len(schemes) / 2) * 0.1
        a.plot(g["auc_TG_P2_mean"], yy, mk[k % len(mk)], ms=3.5, color=CAT[k % len(CAT)], label=sc)
        b.plot(g["auc_P2_mean"], yy, mk[k % len(mk)], ms=3.5, color=CAT[k % len(CAT)])
    a.set_yticks(range(len(order)))
    a.set_yticklabels(order, fontsize=6.5)
    a.set_xlabel("Target-group AUC (P2)")
    b.set_xlabel("Conventional AUC (P2)")
    a.set_title("(a) Target-group AUC", loc="left")
    b.set_title("(b) Conventional AUC", loc="left")
    for ax in (a, b):
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.axvline(0.5, color=INK2, lw=0.6, ls=":")
    a.legend(frameon=False, fontsize=6, loc="lower right")
    fig.tight_layout()
    return _save(fig, out, "figS_cv_design")


def make_all(out: str | Path, cfg: dict) -> list:
    out = Path(out)
    files = []
    for f in (fig_inventory, fig_maps, fig_validation, fig_sensitivity_priority, fig_simulation,
              fig_effort, fig_misspecified, fig_cv_design):
        files += f(out, cfg)
    return files


def fig_benchmark(bench_dir: str | Path) -> list:
    """Figure from ``trace-ls benchmark`` outputs (data-independent)."""
    bd = Path(bench_dir)
    pb = pd.read_csv(bd / "bench_promethee.csv")
    mk = pd.read_csv(bd / "bench_merkle.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    f = pb.dropna(subset=["fast_seconds"])
    nv = pb.dropna(subset=["naive_seconds"])
    a.loglog(f["n"], f["fast_seconds"], "-o", color=CAT[2], lw=1.5, ms=4,
             label="Exact sort/prefix-sum, O(m n log n)")
    a.loglog(nv["n"], nv["naive_seconds"], "-s", color=CAT[1], lw=1.5, ms=4,
             label="Pairwise, dense n x n matrix")
    if "chunked_seconds" in pb:
        ch = pb.dropna(subset=["chunked_seconds"])
        a.loglog(ch["n"], ch["chunked_seconds"], "--^", color=CAT[3], lw=1.5, ms=4,
                 label="Pairwise in row blocks, O(m n$^2$)")
    a.set_xlabel("Alternatives (grid cells), n")
    a.set_ylabel("Run time (s), m = 6 criteria")
    a.set_title("(a) PROMETHEE II net flows", loc="left")
    a.grid(color=GRID, lw=0.5, which="major")
    a.legend(frameon=False, loc="lower right", fontsize=6.5)
    b.loglog(mk["n_records"], mk["build_seconds"], "-o", color=CAT[0], lw=1.5, ms=4,
             label="Tree construction")
    b.loglog(mk["n_records"], mk["verify_seconds"], "-s", color=CAT[6], lw=1.5, ms=4,
             label="Verify one inclusion proof")
    for _, r in mk.iterrows():
        b.annotate(f"{int(r['proof_hashes_max'])}", (r["n_records"], r["verify_seconds"]),
                   textcoords="offset points", xytext=(0, 6), ha="center", fontsize=6, color=INK2)
    b.set_xlabel("Committed records (cells or units)")
    b.set_ylabel("Time (s)")
    b.set_title("(b) Merkle commitment (labels: proof length)", loc="left")
    b.grid(color=GRID, lw=0.5, which="major")
    b.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return _save(fig, bd, "fig7_computational_benchmark")
