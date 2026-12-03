"""Collect every result value used in the manuscript from a completed run.

Usage
    python scripts/report_values.py outputs/westjava [outputs/benchmark]

Writes <run>/manuscript_values.md (human-readable, with ready-to-paste rows
for Tables 3-5) and <run>/manuscript_values.json (key -> value).  Keys match
the yellow placeholders [key] in the manuscript.  Values are read only from
files registered in the provenance ledger; nothing is typed by hand.
Sentences with keys starting with ``text_`` are *suggested* wordings that the
authors must check.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

LABEL = {"slope": "slope", "rain_map": "mean annual precipitation",
         "rain_r3max": "maximum 3-day precipitation", "landcover": "land-cover score",
         "material": "material", "dist_river": "distance to stream"}


def f3(x):
    return f"{x:.3f}"


def rng(a, b, fmt=f3):
    return f"{fmt(a)}–{fmt(b)}"


def main() -> int:
    run = Path(sys.argv[1])
    bench = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    V = {}
    audit = json.loads((run / "inventory_audit.json").read_text())
    qa = json.loads((run / "criteria_qa.json").read_text())
    cm = pd.read_csv(run / "criteria_matrix.csv")
    ev = pd.read_csv(run / "events.csv")
    vs = pd.read_csv(run / "validation_summary.csv")
    st = pd.read_csv(run / "validation_accuracy_strata.csv")
    fit = json.loads((run / "full_fit_models.json").read_text())
    maps = pd.read_csv(run / "susceptibility_maps.csv")
    sc = pd.read_csv(run / "sensitivity_cells.csv")
    sa = pd.read_csv(run / "sensitivity_auc.csv")
    su = pd.read_csv(run / "sensitivity_unit_ranks.csv")
    pr = pd.read_csv(run / "priority_units.csv")
    ext = json.loads((run / "priority_external_check.json").read_text())["external_check"]
    summ = json.loads((run / "run_summary.json").read_text())
    head = json.loads((run / "ledger_head.json").read_text())

    # ---- inventory and grid
    V["inv_n_lineage_links"] = audit["n_lineage_links"]
    sep = audit.get("lineage_separation_m", {})
    V["inv_sep_max_m"] = f"{sep.get('max', float('nan')):.4f}"
    offs = audit.get("lineage_date_offset_counts", {})
    V["inv_date_offsets"] = "; ".join(f"{float(k):+.0f} d for {v} pairs" for k, v in offs.items())
    V["inv_n_st_pairs"] = audit["n_spatiotemporal_pairs"]
    V["inv_n_events_retained"] = audit["n_events_retained"]
    V["inv_n_events_modelled"] = audit["n_events_modelled"]
    V["inv_n_outside"] = audit["n_outside_study_area"]
    q = ev["accuracy_km"].quantile([0.25, 0.5, 0.75])
    V["inv_acc_median_km"] = f"{q[0.5]:g}"
    V["inv_acc_iqr"] = f"{q[0.25]:g}–{q[0.75]:g}"
    V["inv_share_le1km"] = f"{100 * (ev['accuracy_km'] <= 1).mean():.1f}"
    note = qa["criteria_notes"].get("material", "")
    V["material_source"] = ("OpenLandMap clay content (fallback: geological map unavailable)"
                            if "fallback" in note else "the lithology class score of the geological map")
    V["grid_n_cells"] = f"{len(cm):,}"
    V["proj_err_m"] = f"{qa['projection_check_max_error_m']:.2f}"
    V["rain_p5"], V["rain_p95"] = (f"{v:,.0f}" for v in cm["rain_map"].quantile([0.05, 0.95]))
    V["slope_p5"], V["slope_p95"] = (f"{v:.1f}" for v in cm["slope"].quantile([0.05, 0.95]))

    # ---- model agreement
    models = [c for c in maps.columns if c not in ("cell_id", "ensemble")]
    rho = maps[models].rank().corr().to_numpy()                   # full grid
    iu = np.triu_indices(len(models), 1)
    V["rho_min"], V["rho_max"] = f3(rho[iu].min()), f3(rho[iu].max())
    mc = [m for m in models if m.split("-")[0] in ("SAW", "TOPSIS", "PROM")]
    same_w, same_m = [], []
    for a in range(len(mc)):
        for b in range(a + 1, len(mc)):
            fa, wa = mc[a].split("-")
            fb, wb = mc[b].split("-")
            r = rho[models.index(mc[a]), models.index(mc[b])]
            if wa == wb and fa != fb:
                same_w.append(r)
            if fa == fb and wa != wb:
                same_m.append(r)
    V["rho_same_weights"], V["rho_same_method"] = f3(np.mean(same_w)), f3(np.mean(same_m))
    V["text_weights_vs_method"] = ("the choice of weight set rather than the aggregation method"
                                   if np.mean(same_w) > np.mean(same_m)
                                   else "the aggregation method rather than the weight set")
    V["lr_coefs"] = "; ".join(f"{LABEL.get(k, k)} {v:+.2f}" for k, v in fit["lr_std_coef"].items())

    # ---- validation
    i_max, i_min = vs["auc_P1"].idxmax(), vs["auc_P1"].idxmin()
    V["auc_P1_min"], V["worst_P1"] = f3(vs.auc_P1[i_min]), vs.model[i_min]
    V["auc_P1_max"], V["best_P1"] = f3(vs.auc_P1[i_max]), vs.model[i_max]
    V["fold_sd_range"] = rng(vs.auc_P1_fold_sd.min(), vs.auc_P1_fold_sd.max())
    get = lambda m, c: float(vs.loc[vs.model == m, c].iloc[0])
    V["auc_P1_B0"], V["auc_P1_PROMexp"], V["auc_P1_LR"] = (f3(get(m, "auc_P1")) for m in
                                                          ("B0-proposal", "PROM-exp", "LR"))
    d = vs.auc_P2_mean - vs.auc_P1
    V["auc_delta_range"] = f"{d.min():+.3f} to {d.max():+.3f}"
    V["p2_width_mean"] = f3((vs.auc_P2_hi - vs.auc_P2_lo).mean())
    tau = kendalltau(vs.auc_P1, vs.auc_P2_mean).statistic
    V["kendall_tau"] = f"{tau:.2f}"  # noqa
    j = vs["auc_P2_mean"].idxmax()
    V["best_P2"], V["p_best_top"] = vs.model[j], f"{vs.p_best_P2[j]:.3f}"
    # paired comparisons over the same relocation realisations (P2)
    mcf = run / "validation_mc_auc.csv"
    if mcf.exists():
        mca = pd.read_csv(mcf).drop(columns=["realisation"], errors="ignore")
        pairs = [("PROM-exp", "SAW-exp"), ("PROM-exp", "TOPSIS-exp"), ("PROM-exp", "B0-proposal"),
                 ("PROM-lr", "PROM-exp"), ("SAW-lr", "LR"), ("LR-S", "LR"), ("TOPSIS-lr", "PROM-lr")]
        for a, b in pairs:
            if a in mca and b in mca:
                dd = mca[a] - mca[b]
                key = f"p2_{a}_vs_{b}".replace("-", "").replace("B0proposal", "B0")
                V[key] = (f"ΔAUC = {dd.mean():+.3f} [{dd.quantile(0.025):+.3f}, {dd.quantile(0.975):+.3f}], "
                          f"P(>) = {(dd > 0).mean():.3f}")
        lrw = [c for c in ("SAW-lr", "TOPSIS-lr", "PROM-lr") if c in mca]
        if lrw:
            best = mca.idxmax(axis=1)
            V["p_best_lr_weights"] = f"{best.isin(lrw).mean():.3f}"
    for lab, key in (("<= 1 km", "auc_le1_range"), ("> 10 km", "auc_gt10_range")):
        s = st[st.stratum == lab]
        V[key] = (rng(s.auc_P1.min(), s.auc_P1.max()) + f" (n = {int(s.n_events.iloc[0])})") if len(s) else "n/a"
    lr_gain = int(vs.loc[vs.model == "LR-S", "rank_P1"].iloc[0] - vs.loc[vs.model == "LR-S", "rank_P2"].iloc[0])
    changed = vs.model[i_max] != vs.model[j]
    V["text_p2_interpretation"] = (
        f"AUC changed by {d.min():+.3f} to {d.max():+.3f} under P2, the rank correlation between "
        f"P1 and P2 orderings was τ = {tau:.2f}, the best configuration "
        + ("changed" if changed else "did not change")
        + f" ({vs.model[i_max]} under P1, {vs.model[j]} under P2), and LR-S moved "
        + (f"up {lr_gain} rank(s)" if lr_gain > 0 else (f"down {-lr_gain} rank(s)" if lr_gain < 0 else "by no rank"))
        + " relative to its P1 position [CHECK WORDING]")
    V["text_conclusion_p2"] = (
        f"area-based AUC shifted by {d.min():+.3f} to {d.max():+.3f} and the best-ranked configuration "
        + ("changed" if changed else "remained the same") + " [CHECK WORDING]")

    # ---- weight sensitivity and priority
    for kappa in sorted(sa.kappa.unique()):
        s = sa[sa.kappa == kappa].auc_P1_provincewide
        V[f"sens_auc_k{int(kappa)}"] = rng(s.min(), s.max())
    col = [c for c in sc.columns if c.startswith("PROM_k50_p_top")]
    if col:
        p = sc[col[0]]
        V["sens_stable_top_share"] = f"{100 * (p >= 0.95).mean():.1f}"
        V["sens_unstable_share"] = f"{100 * ((p > 0.05) & (p < 0.95)).mean():.1f}"
    V["n_high"] = int((pr.priority_class == "High").sum())
    top5 = pr.sort_values("rank").head(5)
    V["top5_units"] = ", ".join(top5.unit_name.astype(str))
    if len(su):
        m = su.set_index("unit")
        V["n_top5_robust"] = int(sum(m.loc[u, "p_top5"] >= 0.95 for u in top5.unit if u in m.index))
    for k in ("spearman_counts", "spearman_density"):
        key = "spearman_recorded_events" if k == "spearman_counts" else "spearman_density"
        if key in ext:
            V[k] = f"{ext[key]:.2f}"
            V[k + "_ci"] = rng(*ext[key + "_ci"], fmt=lambda x: f"{x:.2f}")
    V["n_units_matched"] = ext.get("n_units", "n/a")
    if "ols_log_density" in ext:
        o = ext["ols_log_density"]
        V["ols_htop"], V["ols_htop_se"] = f"{o['beta'][1]:.2f}", f"{o['se_hc3'][1]:.2f}"
        V["ols_r2"] = f"{o['r2']:.2f}"

    # ---- ledger and verification
    blocks = [json.loads(l) for l in (run / "ledger.jsonl").read_text().splitlines() if l.strip()]
    V["n_blocks"] = len(blocks)                                   # includes genesis and finalise
    V["ledger_kb"] = f"{(run / 'ledger.jsonl').stat().st_size / 1000:.1f}"      # SI kilobytes
    V["n_artefacts"] = sum(len(b["inputs"]) + len(b["outputs"]) for b in blocks)
    V["hashed_mb"] = f"{summ['hashed_bytes'] / 1e6:.1f}"                         # SI megabytes
    V["prov_seconds"] = f"{summ['provenance_seconds']:.2f}"
    V["prov_fraction_pct"] = f"{100 * summ['provenance_fraction_of_total']:.1f}"
    V["total_seconds"] = f"{summ['wall_seconds_total']:.1f}"
    V["cell_proof_len"] = math.ceil(math.log2(len(cm)))
    V["unit_proof_len"] = math.ceil(math.log2(max(len(pr), 2)))
    V["ledger_head"] = head["ledger_head"]
    vr = run / "verify_report.json"
    if vr.exists():
        r = json.loads(vr.read_text()).get("reexecution")
        if r:
            V["reexec_result"] = (f"reproduced all {r['compared']} data outputs bit for bit" if r["ok"]
                                  else f"reproduced {r['compared'] - len(r['mismatched'])} of {r['compared']} "
                                       f"data outputs bit for bit (mismatches: {', '.join(r['mismatched'])})")
    tt = run / "tamper_tests.csv"
    tamper_rows = []
    if tt.exists():
        t = pd.read_csv(tt)
        man = t[t.scenario != "Control (no change)"]
        V["tamper_summary"] = (f"{int(man.detected.sum())} of {len(man)} scenarios were detected; the control "
                               + ("passed" if not bool(t.loc[t.scenario == "Control (no change)", "detected"].iloc[0])
                                  else "FAILED"))
        for _, r in t.iterrows():
            blk = "" if pd.isna(r.get("first_bad_block")) else str(int(r["first_bad_block"]))
            tamper_rows.append(f"| {r.scenario} | {'yes' if r.detected else 'no'} | {r.check} | {blk} |")

    # ---- tables
    t3 = ["| Configuration | AUC P1 | Capture@20% P1 | Fold SD (P1) | AUC P2 mean [95% interval] | P(best) under P2 | Rank P1 → P2 |",
          "|---|---|---|---|---|---|---|"]
    for _, r in vs.iterrows():
        t3.append(f"| {r.model} | {r.auc_P1:.3f} | {100 * r.capture_P1:.1f}% | {r.auc_P1_fold_sd:.3f} | "
                  f"{r.auc_P2_mean:.3f} [{r.auc_P2_lo:.3f}–{r.auc_P2_hi:.3f}] | {r.p_best_P2:.3f} | "
                  f"{int(r.rank_P1)} → {int(r.rank_P2)} |")
    t4 = ["| Rank | Regency/city | H_top | E_top (persons) | Consensus | Rank interval | Class | Recorded events |",
          "|---|---|---|---|---|---|---|---|"]
    sm = su.set_index("unit") if len(su) else None
    for _, r in pr.sort_values("rank").head(10).iterrows():
        iv = (f"{sm.loc[r.unit, 'rank_p2_5']:.0f}–{sm.loc[r.unit, 'rank_p97_5']:.0f}"
              if sm is not None and r.unit in sm.index else "–")
        rec = "" if "recorded_events" not in pr or pd.isna(r.get("recorded_events")) else f"{int(r.recorded_events)}"
        t4.append(f"| {int(r['rank'])} | {r.unit_name} | {r.H_top:.3f} | {r.E_top:,.0f} | {r.consensus:.3f} | "
                  f"{iv} | {r.priority_class} | {rec} |")

    if bench and (bench / "bench_promethee.csv").exists():
        V["benchmark_dir"] = str(bench)

    out_md = [f"# Manuscript values from {run}", "",
              "Values are read from ledger-registered outputs. Keys starting with `text_` are suggested "
              "wordings to be checked by the authors.", "", "| Key | Value |", "|---|---|"]
    out_md += [f"| {k} | {v} |" for k, v in V.items()]
    out_md += ["", "## Table 3", ""] + t3 + ["", "## Table 4", ""] + t4
    if tamper_rows:
        out_md += ["", "## Table 7 (controlled manipulation)", "", "| Scenario | Detected | Check | First inconsistent block |", "|---|---|---|---|"] + tamper_rows
    (run / "manuscript_values.md").write_text("\n".join(out_md) + "\n")
    (run / "manuscript_values.json").write_text(json.dumps({k: str(v) for k, v in V.items()}, indent=2))
    print("\n".join(out_md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
