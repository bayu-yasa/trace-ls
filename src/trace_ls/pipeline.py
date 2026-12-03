"""End-to-end TRACE-LS workflow; every step is committed to the provenance ledger."""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import __version__
from .criteria import build_criteria, proposal_class_scores
from .geo import lonlat_to_utm
from .hashing import _normalise
from .inventory import filter_events, harmonise, read_source
from .ledger import Ledger, ledger_overhead
from .mcdm import percentile_rank
from .merkle import MerkleTree
from .priority import aggregate_units, external_check, join_counts, rank_units
from .sensitivity import summarise_unit_ranks, weight_monte_carlo
from .validation import (Context, assign_folds, cross_fit, default_specs, evaluate,
                         extra_specs, promethee_threshold_sensitivity,
                         full_fit)
from .weights import expert_weights




def cell_records(maps: pd.DataFrame, cm: pd.DataFrame) -> list:
    """Self-describing cell records committed in the cell Merkle tree.

    Each record holds the cell id, its UTM centre (integer metres) and the
    percentile of every model, so that a proof identifies the location it refers to.
    """
    df = maps.copy()
    df.insert(1, "x_m", np.rint(cm["x_m"].to_numpy()).astype(np.int64))
    df.insert(2, "y_m", np.rint(cm["y_m"].to_numpy()).astype(np.int64))
    return df.to_dict("records")

def _unit_id(u):
    """Integer unit codes stay integers (14.0 -> 14); anything else is kept as text."""
    try:
        f = float(u)
        return int(f) if f.is_integer() else str(u)
    except (TypeError, ValueError):
        return str(u)

def _csv(df: pd.DataFrame, path: Path) -> Path:
    df.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
    return path


def _json(obj, path: Path) -> Path:
    path.write_text(json.dumps(_normalise(obj), indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return path


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def read_grid(parts: list, cfg: dict) -> pd.DataFrame:
    frames = [pd.read_csv(p, low_memory=False) for p in parts]
    g = frames[0]
    for f in frames[1:]:
        for d in (g, f):
            d["_kx"] = np.rint(d["x_m"]).astype(np.int64)
            d["_ky"] = np.rint(d["y_m"]).astype(np.int64)
        keep = [c for c in f.columns if c not in g.columns or c in ("_kx", "_ky")]
        g = g.merge(f[keep], on=["_kx", "_ky"], how="inner", validate="one_to_one")
    g = g.drop(columns=[c for c in ("_kx", "_ky", "system:index", ".geo") if c in g.columns])
    if "cell_id" not in g.columns:
        g.insert(0, "cell_id", [f"c{i:07d}" for i in range(len(g))])
    return g.sort_values(["y_m", "x_m"]).reset_index(drop=True)


class Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, name):
        timer = self

        class _T:
            def __enter__(self):
                self.t0 = time.perf_counter()

            def __exit__(self, *a):
                timer.t[name] = timer.t.get(name, 0.0) + time.perf_counter() - self.t0
        return _T()


def run(config_path: str | Path, out_dir: str | Path | None = None, force: bool = False,
        make_figures: bool = True, deterministic_time: bool = False) -> dict:
    cfg = load_config(config_path)
    base = Path.cwd()
    out = Path(out_dir or cfg["paths"]["out_dir"])
    if out.exists() and (out / "ledger.jsonl").exists():
        if not force:
            raise FileExistsError(f"{out}/ledger.jsonl exists; use --force to start a new run")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "proofs").mkdir(exist_ok=True)
    led = Ledger(out / "ledger.jsonl", base, deterministic_time=deterministic_time)
    T = Timer()
    ss = np.random.SeedSequence(int(cfg["seed"]))
    rng_fold, rng_bg, rng_mc, rng_sens, rng_boot, rng_tg = [np.random.default_rng(s) for s in ss.spawn(6)]

    led.genesis({"project": cfg.get("project"), "trace_ls_version": __version__,
                 "seed": cfg["seed"], "config_file": Path(config_path).name,
                 "argv": [Path(a).name for a in sys.argv[1:]]})

    # ------------------------------------------------------------ 1 inputs
    p = cfg["paths"]
    in_files = [(config_path, "config")] + [(g, "data") for g in p["grid_parts"]]
    if p.get("admin"):
        in_files.append((p["admin"], "data"))
    in_files += [(s["path"], "data") for s in p["inventory"]]
    if p.get("unit_counts") and Path(p["unit_counts"]).exists():
        in_files.append((p["unit_counts"], "data"))
    # code and documents that produced the inputs outside this package (Earth Engine
    # extraction script, lithology preparation script and score table, source workbook)
    for src in p.get("sources", []) or []:
        if Path(src).exists():
            in_files.append((src, "source"))
        else:
            raise FileNotFoundError(f"registered source file not found: {src}")
    led.append("register_inputs", "raw inputs and configuration",
               params={"config": cfg}, inputs=[led.artefact(f, k) for f, k in in_files])

    # ------------------------------------------------------------ 2 grid / criteria
    with T("criteria"):
        grid = read_grid(p["grid_parts"], cfg)
        gx, gy = lonlat_to_utm(grid["lon"], grid["lat"], cfg["grid"]["utm_zone"],
                               cfg["grid"]["utm_south"])
        proj_err = float(np.max(np.hypot(gx - grid["x_m"], gy - grid["y_m"])))
        crit = build_criteria(grid, cfg)
        cells = grid.loc[crit.valid].reset_index(drop=True)
        cm = cells[["cell_id", "x_m", "y_m", "lon", "lat"]].copy()
        cm["adm2_code"] = cells["adm2_code"] if "adm2_code" in cells else -1
        cm["pop"] = cells["pop"].clip(lower=0) if "pop" in cells else 0.0
        bu_col = cfg.get("builtup_fraction_column", "lc_50")
        if bu_col in cells:
            cm["builtup"] = cells[bu_col].clip(lower=0)
        for j, cid in enumerate(crit.ids):
            cm[cid] = crit.X[:, j]
    f_cm = _csv(cm, out / "criteria_matrix.csv")
    qa = {"projection_check_max_error_m": proj_err, "criteria_notes": crit.notes,
          "criteria": crit.ids, "directions": crit.directions,
          "criteria_summary": cm[crit.ids].describe().to_dict()}
    f_qa = _json(qa, out / "criteria_qa.json")
    led.append("criteria", "criterion matrix from the exported analysis grid",
               params={k: cfg[k] for k in ("grid", "criteria", "water_fraction_column",
                                            "max_water_fraction")},
               inputs=[led.artefact(g) for g in p["grid_parts"]],
               outputs=[led.artefact(f_cm), led.artefact(f_qa)],
               summary={"n_cells_valid": int(len(cm)), "projection_check_max_error_m": proj_err})

    # ------------------------------------------------------------ 3 inventory
    with T("inventory"):
        icfg = cfg["inventory"]
        srcs, src_notes = [], {}
        for s in p["inventory"]:
            df, notes = read_source(s, icfg.get("unknown_accuracy_km", 25))
            srcs.append(df)
            src_notes[s["name"]] = notes
        res = harmonise(srcs, icfg.get("lineage", []), icfg)
        ev, n_out_period = filter_events(res["events"], icfg.get("year_min"), icfg.get("year_max"))
        ex, ey = lonlat_to_utm(ev["lon"], ev["lat"], cfg["grid"]["utm_zone"], cfg["grid"]["utm_south"])
        ev["x_m"], ev["y_m"] = ex, ey
        from .geo import GridIndex
        gidx = GridIndex(cm["x_m"].to_numpy(), cm["y_m"].to_numpy(), cfg["grid"]["cell_size_m"])
        rows, dist = gidx.nearest_rows(ex, ey, float(icfg.get("max_snap_distance_m", 750)))
        ev["row"] = rows
        ev["snap_distance_m"] = dist
        n_outside = int((rows < 0).sum())
        ev = ev[ev["row"] >= 0].reset_index(drop=True)
        ev["cell_id"] = cm["cell_id"].to_numpy()[ev["row"]]
    audit = dict(res["audit"])
    audit.update({"source_notes": src_notes, "n_outside_period": n_out_period,
                  "n_outside_study_area": n_outside, "n_events_modelled": int(len(ev))})
    f_ev = _csv(ev.assign(date=ev["date"].dt.strftime("%Y-%m-%d")), out / "events.csv")
    f_lk = _csv(res["linked"], out / "inventory_lineage_links.csv")
    f_dc = _csv(res["decisions"], out / "inventory_decisions.csv")
    f_au = _json(audit, out / "inventory_audit.json")
    led.append("inventory", "harmonisation, lineage audit and de-duplication",
               params=icfg, inputs=[led.artefact(s["path"]) for s in p["inventory"]],
               outputs=[led.artefact(f) for f in (f_ev, f_lk, f_dc, f_au)],
               summary={k: audit[k] for k in ("n_records_total", "n_lineage_links",
                                              "n_spatiotemporal_pairs", "n_events_modelled")})

    # ------------------------------------------------------------ 4 context & weights
    with T("context"):
        if "fallback" in crit.notes.get("material", ""):
            cfg["proposal_scheme"].setdefault("tertile_classes", [])
            if "material" not in cfg["proposal_scheme"]["tertile_classes"]:
                cfg["proposal_scheme"]["tertile_classes"].append("material")
        b0, b0_used, b0_w = proposal_class_scores(cells, crit, cfg)
        ctx = Context.build(crit.X, crit.directions, crit.ids, cm["x_m"], cm["y_m"],
                            cfg["grid"]["cell_size_m"], cfg, b0=b0)
        if "litho_group" in cells.columns and "material" in crit.ids and "fallback" not in crit.notes.get("material", ""):
            ctx.set_lithology_groups(cells["litho_group"].to_numpy())
        w_exp = expert_weights(crit.ids, cfg["weights"]["expert"])
    wdoc = {"criteria": crit.ids, "expert": w_exp, "entropy": ctx.w["ent"], "critic": ctx.w["crit"],
            "promethee_q": ctx.prom_q, "promethee_p": ctx.prom_p,
            "proposal_scheme": {"criteria": b0_used, "weights": b0_w,
                                "tertile_classes": cfg["proposal_scheme"].get("tertile_classes", [])}}
    f_w = _json(wdoc, out / "weights.json")
    led.append("weights", "expert, entropy and CRITIC weights; PROMETHEE thresholds",
               params={"weights": cfg["weights"], "promethee": cfg["promethee"],
                       "proposal_scheme": cfg["proposal_scheme"]},
               inputs=[led.artefact(f_cm)], outputs=[led.artefact(f_w)])

    # ------------------------------------------------------------ 5 folds
    vcfg = cfg["validation"]
    with T("folds"):
        ev_rows = ev["row"].to_numpy()
        cell_fold, block = assign_folds(cm["x_m"], cm["y_m"], ev_rows,
                                        vcfg["block_size_km"] * 1000.0, vcfg["n_folds"], rng_fold)
        n_bg = int(vcfg.get("background_ratio", 10) * len(ev))
        bg_rows = np.sort(rng_bg.choice(len(cm), size=min(n_bg, len(cm)), replace=False))
        # target-group background for LR-TG: drawn in proportion to population, so that
        # background and reported events share the reporting (exposure) bias
        wpop = np.clip(cm["pop"].to_numpy(float), 0, None) + 1e-9
        bg_tg_rows = np.sort(rng_tg.choice(len(cm), size=min(n_bg, len(cm)), replace=False,
                                           p=wpop / wpop.sum()))
    f_fold = _csv(pd.DataFrame({"cell_id": cm["cell_id"], "block": block, "fold": cell_fold}),
                  out / "cell_folds.csv")
    f_bg = _csv(pd.DataFrame({"cell_id": cm["cell_id"].to_numpy()[bg_rows]}), out / "background_cells.csv")
    f_bgt = _csv(pd.DataFrame({"cell_id": cm["cell_id"].to_numpy()[bg_tg_rows]}),
                 out / "background_cells_target_group.csv")
    led.append("folds", "spatial blocks, folds and background sample",
               params={k: vcfg[k] for k in ("block_size_km", "n_folds", "background_ratio")},
               outputs=[led.artefact(f_fold), led.artefact(f_bg), led.artefact(f_bgt)],
               summary={"n_blocks": int(block.max() + 1), "n_background": int(len(bg_rows)),
                        "events_per_fold": np.bincount(cell_fold[ev_rows],
                                                       minlength=vcfg["n_folds"]).tolist()})

    # ------------------------------------------------------------ 6 susceptibility maps
    specs = default_specs()
    extra = [e for e in vcfg.get("extra_models", ["LR-TG", "LR-L", "LR-B", "PROM-lrb"])
             if e != "LR-L" or ctx.XL is not None]
    if any(e == "LR-B" or e.endswith("-lrb") for e in extra):
        # reporting-bias covariate: catalogue events are reported where people live
        ctx.set_bias_covariate(np.log1p(np.clip(cm["pop"].to_numpy(float), 0, None)), "log1p_pop")
    specs += extra_specs(extra)
    C = float(vcfg.get("logistic_C", 1.0))
    # ensembles: a hazard ensemble is a configuration like any other (cross-validated in step 7);
    # the operational map is the ensemble named in priority.hazard_ensemble
    ensembles = {k: list(v) for k, v in (vcfg.get("ensembles") or {}).items()}
    hz_name = cfg["priority"].get("hazard_ensemble")
    if hz_name is None:                       # configurations of release <= 1.1
        hz_name = "ensemble"
        ensembles[hz_name] = list(cfg["priority"]["hazard_models"])
    hz_models = ensembles[hz_name]
    with T("susceptibility"):
        scores, pct_full, fit_info = full_fit(ctx, specs, w_exp, ev_rows, bg_rows, C, bg_tg_rows=bg_tg_rows)
        maps = pd.DataFrame({"cell_id": cm["cell_id"]})
        for k, v in pct_full.items():
            maps[k] = np.round(v, 6)
        for e_name, members in ensembles.items():
            pct_full[e_name] = percentile_rank(np.mean([pct_full[m] for m in members], axis=0))
            maps[e_name] = np.round(pct_full[e_name], 6)
        ens = pct_full[hz_name]
    f_maps = _csv(maps, out / "susceptibility_maps.csv")
    f_fit = _json(fit_info, out / "full_fit_models.json")
    roots = {}
    if cfg.get("ledger", {}).get("cell_merkle", True):
        with T("merkle_cells"):
            recs = cell_records(maps, cm)
            tree_cells = MerkleTree.from_records(recs)
            roots["cells"] = tree_cells.root
    led.append("susceptibility", "full-fit susceptibility percentiles for all models",
               params={"models": [s.__dict__ for s in specs], "logistic_C": C,
                       "ensembles": ensembles, "hazard_ensemble": hz_name},
               inputs=[led.artefact(f_cm), led.artefact(f_w), led.artefact(f_ev), led.artefact(f_bg), led.artefact(f_bgt)],
               outputs=[led.artefact(f_maps), led.artefact(f_fit)], merkle_roots=roots,
               summary={"n_models": len(specs)})

    # ------------------------------------------------------------ 7 validation
    with T("validation"):
        pct_cf, fold_info, fold_scores = cross_fit(ctx, specs, w_exp, ev_rows, cell_fold, bg_rows, C,
                                                   bg_tg_rows=bg_tg_rows, ensembles=ensembles)
        val = evaluate(ctx, pct_cf, ev, cell_fold, cfg, rng_mc, pop=cm["pop"].to_numpy(),
                       fold_scores=fold_scores)
    f_vs = _csv(val["summary"], out / "validation_summary.csv")
    f_vt = _csv(val["strata"], out / "validation_accuracy_strata.csv")
    f_ve = _csv(val["per_event"], out / "validation_per_event.csv")
    f_vm = _csv(val["mc_auc"], out / "validation_mc_auc.csv")
    with T("validation"):
        sett = cfg.get("promethee", {}).get("sensitivity",
                                             [[0.0, 0.0], [0.0, 0.05], [0.0, 0.2], [0.05, 0.5], [0.0, 1.0]])
        thr = promethee_threshold_sensitivity(ctx, w_exp, ev_rows, cell_fold, [tuple(x) for x in sett],
                                              mc_rows=val["mc_rows"])
    # wall-clock times are not reproducible: keep them out of the data output (run_summary.json)
    thr_seconds = thr.pop("seconds").round(4).tolist() if "seconds" in thr else []
    f_vth = _csv(thr, out / "promethee_thresholds.csv")
    f_vp = _csv(val["pairs"], out / "validation_pairs.csv")
    f_vq = _csv(val["p2_priors"], out / "validation_p2_priors.csv")
    f_vf = _json({"folds": fold_info, "mc_fallback_rate": val["mc_fallback_rate"],
                  "share_relocations_outside_fold": val["share_relocations_outside_fold"]},
                 out / "validation_folds.json")
    led.append("validation", "spatial block CV; point (P1) and positional Monte Carlo (P2)",
               params=vcfg, inputs=[led.artefact(f_fold), led.artefact(f_ev), led.artefact(f_bg)],
               outputs=[led.artefact(f) for f in (f_vs, f_vt, f_ve, f_vm, f_vf, f_vp, f_vq, f_vth)],
               summary={"best_P1": val["summary"].sort_values("auc_P1").iloc[-1]["model"],
                        "best_P2": val["summary"].sort_values("auc_P2_mean").iloc[-1]["model"]})

    # ------------------------------------------------------------ 7b known-truth experiment
    scfg = cfg.get("simulation", {}) or {}
    if scfg.get("enabled", False):
        from .simulation import run_experiment
        with T("simulation"):
            sim = run_experiment(out, out / "simulation", n_rep=int(scfg.get("n_rep", 200)),
                                 n_real=int(scfg.get("n_real", 50)),
                                 bg_ratio=int(vcfg.get("background_ratio", 10)),
                                 seed=int(scfg.get("seed", int(cfg["seed"]) + 1)),
                                 cell_size=float(cfg["grid"]["cell_size_m"]),
                                 criteria=crit.ids, directions=crit.directions, expert_w=w_exp,
                                 calib_bg_ratio=int(scfg.get("calibration_bg_ratio", 20)))
        sim_files = sorted((out / "simulation").glob("sim_*"))
        led.append("simulation", "known-truth experiment calibrated on the harmonised catalogue",
                   params=scfg, inputs=[led.artefact(f_cm), led.artefact(f_ev)],
                   outputs=[led.artefact(f) for f in sim_files],
                   summary={"gamma_hat": sim["meta"]["gamma_hat"],
                            "calibrated_beta_per_sd": sim["meta"]["calibrated_beta_per_sd"]})

    # ------------------------------------------------------------ 7c training under positional uncertainty
    pcfg = cfg.get("positional", {}) or {}
    if pcfg.get("enabled", False):
        from .positional import MODELS as POS_MODELS, PAIRS as POS_PAIRS, cross_fit_positional, run_simulation
        if ctx.XB is None:
            ctx.set_bias_covariate(np.log1p(np.clip(cm["pop"].to_numpy(float), 0, None)), "log1p_pop")
        pdir = out / "positional"
        pdir.mkdir(exist_ok=True)
        seed = int(cfg["seed"])
        # own streams: the earlier steps and their outputs are unchanged by this step
        rng_pos = np.random.default_rng(np.random.SeedSequence([seed, 7]))
        # evaluation replays the stream of the main validation (same relocations and bootstrap
        # replicates), so LR, LR-S and LR-B reproduce Table-4 values and all differences are paired
        rng_eval = np.random.default_rng(np.random.SeedSequence(seed).spawn(6)[2])
        with T("positional"):
            pct_pos, pos_info, _, pos_fold_scores = cross_fit_positional(
                ctx, ev, cell_fold, bg_rows, C, rng_pos, n_mc=int(pcfg.get("mc_relocations", 50)),
                em_max_iter=int(pcfg.get("em_max_iter", 200)), em_tol=float(pcfg.get("em_tol", 1e-6)),
                return_fold_scores=True)
            ecfg = dict(cfg)
            ecfg["validation"] = dict(vcfg, pairs=[list(pr) for pr in POS_PAIRS])
            pval = evaluate(ctx, pct_pos, ev, cell_fold, ecfg, rng_eval, pop=cm["pop"].to_numpy(),
                            fold_scores=pos_fold_scores)
            psim_cfg = pcfg.get("simulation", {}) or {}
            if scfg.get("enabled", False):
                beta_sim = [sim["meta"]["calibrated_beta_per_sd"][c] for c in crit.ids]
                gamma_sim = float(sim["meta"]["gamma_used"])
            else:
                from .simulation import calibrate
                Zc = (crit.X - crit.X.mean(0)) / crit.X.std(0)
                b_c, gamma_sim = calibrate(Zc, np.log1p(np.clip(cm["pop"].to_numpy(float), 0, None)), ev_rows,
                                           np.random.default_rng(np.random.SeedSequence([seed, 8])))
                beta_sim = list(b_c)
            psim = None
            if psim_cfg.get("enabled", True):
                psim = run_simulation(out, pdir, beta_sim, gamma_sim, crit.ids,
                                      n_rep=int(psim_cfg.get("n_rep", 100)),
                                      n_mc=int(psim_cfg.get("mc_relocations", 20)),
                                      bg_ratio=int(vcfg.get("background_ratio", 10)), seed=seed + 2,
                                      cell_size=float(cfg["grid"]["cell_size_m"]),
                                      support_radius_km=float(vcfg.get("support_radius_km", 5.0)),
                                      em_max_iter=int(pcfg.get("em_max_iter", 200)),
                                      em_tol=float(pcfg.get("em_tol", 1e-6)))
        f_ps = _csv(pval["summary"], pdir / "pos_validation_summary.csv")
        f_pp = _csv(pval["pairs"], pdir / "pos_validation_pairs.csv")
        f_pt = _csv(pval["strata"], pdir / "pos_validation_accuracy_strata.csv")
        f_pq = _csv(pval["p2_priors"], pdir / "pos_validation_p2_priors.csv")
        f_pc = _json({"models": POS_MODELS, **pos_info}, pdir / "pos_coefficients.json")
        p_files = [f_ps, f_pp, f_pt, f_pq, f_pc] + (sorted(pdir.glob("pos_sim_*")) if psim else [])
        led.append("positional", "training under positional uncertainty (Monte Carlo relocation, "
                   "location-error EM) and its known-truth test",
                   params=pcfg, inputs=[led.artefact(f_cm), led.artefact(f_ev), led.artefact(f_fold),
                                        led.artefact(f_bg)],
                   outputs=[led.artefact(f) for f in p_files],
                   summary={"em_iterations_full_fit": pos_info["full_fit"]["LR-EM"]["iterations"],
                            "best_TG_P2": pval["summary"].sort_values("auc_TG_P2_mean").iloc[-1]["model"]
                            if "auc_TG_P2_mean" in pval["summary"] else None})

    unit_names = {}
    if p.get("admin") and Path(p["admin"]).exists():
        adm = pd.read_csv(p["admin"])
        unit_names = dict(zip(adm["adm2_code"], adm["adm2_name"].astype(str)))
    cell_area = (cfg["grid"]["cell_size_m"] / 1000.0) ** 2
    seed = int(cfg["seed"])
    Zc = (crit.X - crit.X.mean(0)) / crit.X.std(0)
    lp_all = np.log1p(np.clip(cm["pop"].to_numpy(float), 0, None))
    if scfg.get("enabled", False):
        beta_c = np.array([sim["meta"]["calibrated_beta_per_sd"][c] for c in crit.ids])
        gamma_c = float(sim["meta"]["gamma_hat"])
    else:
        from .simulation import calibrate
        beta_c, gamma_c = calibrate(Zc, lp_all, ev_rows, np.random.default_rng(np.random.SeedSequence([seed, 8])),
                                    bg_ratio=int(scfg.get("calibration_bg_ratio", 20)))

    # ------------------------------------------------------------ 7d reporting effort vs independent records
    efc = cfg.get("effort", {}) or {}
    att = None
    if efc.get("enabled", False) and p.get("unit_counts") and Path(p["unit_counts"]).exists() and unit_names:
        from .effort import (UnitAggregator, attribution_share, calibrate_share, calibration_curve,
                             em_corrected_share, external_agreement, map_population_correlation,
                             severity_contrast, share_sweep)
        edir = out / "effort"
        edir.mkdir(exist_ok=True)
        rng_eff = np.random.default_rng(np.random.SeedSequence([seed, 11]))
        with T("effort"):
            units_df = pd.DataFrame({"unit": list(unit_names), "unit_name": [unit_names[u] for u in unit_names]})
            jc, _ = join_counts(units_df, pd.read_csv(p["unit_counts"]), cfg["priority"].get("counts", {}))
            jc = jc.dropna(subset=["recorded_events"]).sort_values("unit").reset_index(drop=True)
            units_e = jc["unit"].to_numpy(float)
            D_e = jc["recorded_events"].to_numpy(float)
            agg = UnitAggregator(cm["adm2_code"].to_numpy(), units_e)
            area_e = agg.sum(np.full(len(cm), cell_area))
            pop_e = agg.sum(np.clip(cm["pop"].to_numpy(float), 0, None))
            xy = (cm["x_m"].to_numpy(float), cm["y_m"].to_numpy(float))
            att = attribution_share(Zc, lp_all, ev_rows, beta_c, gamma_c, agg, D_e, rng_eff,
                                    n_boot=int(efc.get("n_boot", 200)),
                                    bg_ratio=int(scfg.get("calibration_bg_ratio", 20)), xy=xy)
            sev = severity_contrast(Zc, lp_all, ev_rows, ev["fatalities"].fillna(0).to_numpy(float) > 0,
                                    rng_eff, n_boot=int(efc.get("n_boot_severity", 200)), xy=xy)
            # positional error attenuates the fitted coefficients and biases s_hat: calibrate the
            # estimator by simulation (parametric bootstrap) and check with EM-corrected coefficients
            cal_t, cal_curve = calibration_curve(Zc, lp_all, beta_c, gamma_c, agg, float(D_e.sum()),
                                                 att["sigma_log"], ev["accuracy_km"].to_numpy(float), ctx.grid,
                                                 rng_eff, s_values=tuple(efc.get("calibration_shares",
                                                                                 [0.0, 0.25, 0.5, 0.75, 1.0])),
                                                 n_rep=int(efc.get("calibration_reps", 60)),
                                                 bg_ratio=int(scfg.get("calibration_bg_ratio", 20)))
            s_cal = calibrate_share(att["s_hat"], cal_curve)
            ci_cal_prof = [calibrate_share(v, cal_curve) for v in att["ci_profile"]]
            ci_cal_boot = ([calibrate_share(v, cal_curve) for v in att["ci_bootstrap"]]
                           if att.get("ci_bootstrap") else None)
            em_share = (em_corrected_share(Zc, lp_all, ev, ctx.grid, agg, D_e,
                                           bg_ratio=int(scfg.get("calibration_bg_ratio", 20)), rng=rng_eff)
                        if efc.get("em_check", True) else None)
            s_hat = float(np.clip(s_cal, 0.0, 1.0))
            lo_b, hi_b = (ci_cal_boot or ci_cal_prof)
            s_vals = sorted({round(float(v), 2) for v in np.arange(0.0, 1.0001, 0.05)} |
                            {round(s_hat, 2), round(float(np.clip(lo_b, 0, 1)), 2), round(float(np.clip(hi_b, 0, 1)), 2),
                             round(float(np.clip(att["s_hat"], 0, 1)), 2)})
            s_vals = [v for v in s_vals if 0.0 <= v <= 1.0]
            sw_pairs = [tuple(x) for x in efc.get("pairs", [["LR-B", "LR"], ["PROM-exp", "LR"], ["ENS-2", "LR"],
                                                         ["PROM-lrb", "PROM-lr"], ["LR-B(s)", "LR-B"],
                                                         ["PROM-exp", "LR-B"], ["ENS-2", "LR-B"]])]
            sw_auc, sw_pairs_t, breakeven, sw_wide = share_sweep(
                val["rankers"], fold_scores["LR-B"], [fi["lrb_bias_coef_unstd"] for fi in fold_info], lp_all,
                cm["pop"].to_numpy(float), gamma_c, s_vals, cell_fold[ev_rows], val["mc_rows"], val["blocks"],
                rng_eff, sw_pairs, cell_fold, n_boot=int(efc.get("n_boot_sweep", 500)))
            ext_ag = external_agreement(pct_full, agg, D_e, area_e, pop_e, val["summary"], rng_eff,
                                        n_boot=int(efc.get("n_boot_agreement", 1000)),
                                        sweep_auc={"effort_adjusted_s_hat": sw_wide[round(s_hat, 2)]})
            popcorr = map_population_correlation(pct_full, lp_all, list(val["summary"]["model"]))
        f_e = [_json({"s_hat_raw": att["s_hat"], "ci_profile_raw": att["ci_profile"],
                      "ci_bootstrap_raw": att.get("ci_bootstrap"), "bootstrap_mean_raw": att.get("bootstrap_mean"),
                      "s_calibrated": s_cal, "ci_profile_calibrated": ci_cal_prof,
                      "ci_bootstrap_calibrated": ci_cal_boot, "s_used": s_hat,
                      "em_corrected": em_share,
                      "calibration_curve": cal_curve.to_dict("records"),
                      "sigma_log": att["sigma_log"], "gamma": att["gamma"], "beta_per_sd": dict(zip(crit.ids, beta_c)),
                      "r2_log_s0": att["r2_log_s0"], "r2_log_s_hat": att["r2_log_s_hat"], "r2_log_s1": att["r2_log_s1"],
                      "effort_exponent_s_used_gamma": s_hat * gamma_c,
                      "n_units": int(len(D_e)), "units": units_e.tolist(),
                      "loo_s_hat_range": [float(att["loo"]["s_hat"].min()), float(att["loo"]["s_hat"].max())],
                      "severity_contrast": sev, "breakeven_s": breakeven,
                      "external_agreement": {k: v for k, v in ext_ag.items() if k != "table"},
                      "map_population_spearman": popcorr},
                     edir / "attribution_share.json"),
               _csv(att["profile"], edir / "attribution_profile.csv"),
               _csv(att["loo"], edir / "attribution_loo.csv"),
               _csv(att["bootstrap"], edir / "attribution_bootstrap.csv"),
               _csv(cal_t, edir / "attribution_calibration.csv"),
               _csv(att["predicted_log_counts"], edir / "attribution_predicted_counts.csv"),
               _csv(sw_auc, edir / "share_sweep_auc.csv"),
               _csv(sw_pairs_t, edir / "share_sweep_pairs.csv"),
               _csv(ext_ag["table"].assign(map_population_spearman=ext_ag["table"]["model"].map(popcorr)),
                    edir / "external_agreement.csv")]
        led.append("effort", "attribution of the population gradient to reporting effort, tested with "
                   "independent village records; effort-adjusted validation sweep",
                   params=efc, inputs=[led.artefact(f_cm), led.artefact(f_ev), led.artefact(p["unit_counts"]),
                                       led.artefact(f_maps), led.artefact(f_vs)],
                   outputs=[led.artefact(f) for f in f_e],
                   summary={"s_hat_raw": att["s_hat"], "s_calibrated": s_cal,
                            "ci_bootstrap_calibrated": ci_cal_boot})

    # ------------------------------------------------------------ 7e known truth with misspecified processes
    mcf = cfg.get("misspecified", {}) or {}
    if mcf.get("enabled", False) and att is not None:
        from .misspec import run_family
        mdir = out / "misspecified"
        with T("misspecified"):
            fam = run_family(cm, ev, crit.ids, crit.directions, [w_exp[c] for c in crit.ids] if isinstance(w_exp, dict) else w_exp,
                             beta_c, gamma_c, s_hat, att["sigma_log"], units_e,
                             float(D_e.sum()), pct_full["PROM-exp"], mdir, n_rep=int(mcf.get("n_rep", 200)),
                             n_real=int(mcf.get("n_real", 20)), bg_ratio=int(vcfg.get("background_ratio", 10)),
                             calib_bg_ratio=int(mcf.get("calibration_bg_ratio", 30)), seed=seed + 5,
                             cell_size=float(cfg["grid"]["cell_size_m"]),
                             hubs_lonlat=[tuple(h) for h in mcf.get("media_hubs_lonlat",
                                                                     [[106.8272, -6.1754], [107.6191, -6.9175]])],
                             field_sd=float(mcf.get("field_sd", 0.75)),
                             field_length_m=float(mcf.get("field_length_km", 10.0)) * 1000.0,
                             zone=cfg["grid"]["utm_zone"], south=cfg["grid"]["utm_south"], curve=cal_curve)
        m_files = sorted(mdir.glob("misspec_*"))
        led.append("misspecified", "known-truth test of the validation protocol under processes the models "
                   "do not share", params=mcf, inputs=[led.artefact(f_cm), led.artefact(f_ev)],
                   outputs=[led.artefact(f) for f in m_files],
                   summary={"dgps": list(fam["meta"]["dgps"])})

    # ------------------------------------------------------------ 7f cross-validation design
    dcf = cfg.get("cv_design", {}) or {}
    if dcf.get("enabled", False):
        from .spatialcv import run_schemes, variogram_ranges
        ddir = out / "cv_design"
        ddir.mkdir(exist_ok=True)
        with T("cv_design"):
            vr, vcurves = variogram_ranges(crit.X, crit.ids, cm["x_m"].to_numpy(float), cm["y_m"].to_numpy(float),
                                           np.random.default_rng(np.random.SeedSequence([seed, 30])))
            schemes = dcf.get("schemes", [{"name": "block 25 km", "type": "block", "block_km": 25}])
            S, SP, SA, S_all, SI = run_schemes(ctx, specs, w_exp, ev, bg_rows, bg_tg_rows, C, ensembles, cfg,
                                               cm["pop"].to_numpy(), schemes, seed,
                                               [tuple(x) for x in dcf.get("pairs", [["LR-B", "LR"], ["PROM-exp", "LR"],
                                                                                   ["ENS-2", "LR"], ["PROM-exp", "LR-B"]])],
                                               n_boot=int(dcf.get("n_boot", 500)), main_fold=cell_fold)
        d_files = [_csv(vr, ddir / "variogram_ranges.csv"), _csv(vcurves, ddir / "variogram_curves.csv"),
                   _csv(S, ddir / "cv_design_summary.csv"), _csv(SP, ddir / "cv_design_pairs.csv"),
                   _csv(SA, ddir / "cv_design_agreement.csv"), _csv(S_all, ddir / "cv_design_repeats.csv"),
                   _csv(SI, ddir / "cv_design_folds.csv")]
        led.append("cv_design", "validation repeated for other cross-validation designs; criterion "
                   "autocorrelation ranges", params=dcf, inputs=[led.artefact(f_cm), led.artefact(f_ev),
                                                                  led.artefact(f_bg)],
                   outputs=[led.artefact(f) for f in d_files])

    # ------------------------------------------------------------ 8 sensitivity
    with T("sensitivity"):
        fams = cfg["sensitivity"].get("families", ["SAW", "TOPSIS", "PROM"])
        cstats, s_auc, u_ranks = weight_monte_carlo(
            ctx, w_exp, ev_rows, cfg, rng_sens, unit_codes=cm["adm2_code"].to_numpy(),
            pop=cm["pop"].to_numpy(),
            lr_pct=[pct_full[m] for m in hz_models if m not in {f"{f}-exp" for f in fams}],
            cell_area_km2=cell_area,
            unit_names=unit_names, cell_fold=cell_fold, mc_rows=val["mc_rows"],
            tg_weights=val["tg_weights"], hz_families=[f for f in fams if f"{f}-exp" in hz_models])
        sc = pd.DataFrame({"cell_id": cm["cell_id"]})
        for (kappa, fam), d in cstats.items():
            for stat, v in d.items():
                sc[f"{fam}_k{kappa}_{stat}"] = np.round(v, 6)
        u_unc = summarise_unit_ranks(u_ranks)
    f_sc = _csv(sc, out / "sensitivity_cells.csv")
    f_sa = _csv(s_auc, out / "sensitivity_auc.csv")
    f_su = _csv(u_unc, out / "sensitivity_unit_ranks.csv")
    led.append("sensitivity", "Dirichlet Monte Carlo on expert weights",
               params=cfg["sensitivity"], inputs=[led.artefact(f_cm), led.artefact(f_w)],
               outputs=[led.artefact(f) for f in (f_sc, f_sa, f_su)])

    # ------------------------------------------------------------ 9 priority
    with T("priority"):
        ind = aggregate_units(cm["adm2_code"].to_numpy(), ens, cm["pop"].to_numpy(), cell_area,
                              float(vcfg.get("top_area_fraction", 0.2)),
                              keep_units=set(unit_names) or None)
        ind["unit_name"] = ind["unit"].map(unit_names).fillna(ind["unit"].astype(str))
        ranked = rank_units(ind, cfg["priority"]["criteria"], cfg["priority"].get("promethee"),
                            method=cfg["priority"].get("method", "PROM"))
        ext, diag = {"note": "no independent counts supplied"}, {}
        cpath = p.get("unit_counts")
        if cpath and Path(cpath).exists():
            ranked, diag = join_counts(ranked, pd.read_csv(cpath), cfg["priority"].get("counts", {}))
            if "slope" in cm.columns:
                ms = cm.groupby("adm2_code")["slope"].mean()
                ranked["mean_slope"] = ranked["unit"].map(ms)
            ext = external_check(ranked, rng_boot, int(cfg["priority"].get("bootstrap", 2000)))
        cfg_digest = led.blocks[1]["params_sha256"]
        recs = []
        for _, r in ranked.iterrows():
            recs.append({"unit": _unit_id(r["unit"]),
                         "unit_name": str(r["unit_name"]),
                         "H_top": round(float(r["H_top"]), 6), "E_top": round(float(r["E_top"]), 3),
                         "E_share": round(float(r["E_share"]), 6),
                         "score_SAW": round(float(r["score_SAW"]), 6),
                         "score_TOPSIS": round(float(r["score_TOPSIS"]), 6),
                         "score_PROM": round(float(r["score_PROM"]), 6),
                         "priority_score": round(float(r["priority_score"]), 6), "rank": int(r["rank"]),
                         "priority_class": str(r["priority_class"]), "config_sha256": cfg_digest})
        tree_u = MerkleTree.from_records(recs)
        proof_files = []
        if cfg.get("ledger", {}).get("write_unit_proofs", True):
            for i, rec in enumerate(recs):
                doc = {"unit": rec["unit"], "record": rec, "proof": tree_u.proof(i),
                       "root": tree_u.root, "ledger_step": "priority", "root_key": "units",
                       "how_to_verify": "trace-ls verify-proof <this file> --ledger ledger.jsonl"}
                proof_files.append(_json(doc, out / "proofs" / f"unit_{rec['unit']}.json"))
    f_pr = _csv(ranked, out / "priority_units.csv")
    codes = pd.to_numeric(cm["adm2_code"], errors="coerce")
    n_unassigned = int((~codes.isin(list(unit_names))).sum()) if unit_names else int((codes < 0).sum())
    f_pe = _json({"external_check": ext, "name_matching": diag,
                  "cells_without_unit": n_unassigned}, out / "priority_external_check.json")
    led.append("priority", "regency/city mitigation priority and external consistency check",
               params=cfg["priority"], inputs=[led.artefact(f_maps), led.artefact(f_cm)],
               outputs=[led.artefact(f_pr), led.artefact(f_pe)] +
                       [led.artefact(f, "proof") for f in proof_files],
               merkle_roots={"units": tree_u.root},
               summary={"n_units": int(len(ranked))})

    # ------------------------------------------------------------ 10 figures
    fig_files = []
    if make_figures:
        with T("figures"):
            from .figures import make_all
            fig_files = make_all(out, cfg)
        led.append("figures", "figures generated from ledger-registered outputs",
                   outputs=[led.artefact(f, "figure") for f in fig_files])

    # ------------------------------------------------------------ 11 finalise
    timing = dict(T.t)
    timing["file_hashing"] = led.timer.seconds
    prov = led.timer.seconds + T.t.get("merkle_cells", 0.0)
    analysis = sum(v for k, v in T.t.items() if k not in ("figures", "merkle_cells"))
    total = sum(T.t.values()) + led.timer.seconds
    oh = ledger_overhead(out / "ledger.jsonl")
    summary = {"timing_seconds": timing, "wall_seconds_total": total,
               "analysis_seconds": analysis, "provenance_seconds": prov,
               "provenance_fraction_of_total": prov / max(total, 1e-9),
               "hash_overhead_fraction": prov / max(analysis, 1e-9),
               "hashed_bytes": led.timer.bytes, "hashed_files": led.timer.files,
               "promethee_threshold_seconds": thr_seconds, **oh}
    f_rs = _json(summary, out / "run_summary.json")
    led.append("finalise", "run summary and provenance overhead", outputs=[led.artefact(f_rs)],
               summary={"hash_overhead_fraction": summary["hash_overhead_fraction"]})
    led.write_head(out / "ledger_head.json")
    return {"out_dir": str(out), "ledger_head": led.head, "summary": summary}
