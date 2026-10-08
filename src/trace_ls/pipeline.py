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
    with T("susceptibility"):
        scores, pct_full, fit_info = full_fit(ctx, specs, w_exp, ev_rows, bg_rows, C, bg_tg_rows=bg_tg_rows)
        hz_models = cfg["priority"]["hazard_models"]
        ens = percentile_rank(np.mean([pct_full[m] for m in hz_models], axis=0))
        maps = pd.DataFrame({"cell_id": cm["cell_id"]})
        for k, v in pct_full.items():
            maps[k] = np.round(v, 6)
        maps["ensemble"] = np.round(ens, 6)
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
                       "hazard_models": hz_models},
               inputs=[led.artefact(f_cm), led.artefact(f_w), led.artefact(f_ev), led.artefact(f_bg), led.artefact(f_bgt)],
               outputs=[led.artefact(f_maps), led.artefact(f_fit)], merkle_roots=roots,
               summary={"n_models": len(specs)})

    # ------------------------------------------------------------ 7 validation
    with T("validation"):
        pct_cf, fold_info = cross_fit(ctx, specs, w_exp, ev_rows, cell_fold, bg_rows, C, bg_tg_rows=bg_tg_rows)
        val = evaluate(ctx, pct_cf, ev, cell_fold, cfg, rng_mc, pop=cm["pop"].to_numpy())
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
    f_vf = _json({"folds": fold_info, "mc_fallback_rate": val["mc_fallback_rate"]},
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
                                 criteria=crit.ids, directions=crit.directions, expert_w=w_exp)
        sim_files = sorted((out / "simulation").glob("sim_*"))
        led.append("simulation", "known-truth experiment calibrated on the harmonised catalogue",
                   params=scfg, inputs=[led.artefact(f_cm), led.artefact(f_ev)],
                   outputs=[led.artefact(f) for f in sim_files],
                   summary={"gamma_hat": sim["meta"]["gamma_hat"],
                            "calibrated_beta_per_sd": sim["meta"]["calibrated_beta_per_sd"]})

    # ------------------------------------------------------------ 8 sensitivity
    unit_names = {}
    if p.get("admin") and Path(p["admin"]).exists():
        adm = pd.read_csv(p["admin"])
        unit_names = dict(zip(adm["adm2_code"], adm["adm2_name"].astype(str)))
    cell_area = (cfg["grid"]["cell_size_m"] / 1000.0) ** 2
    with T("sensitivity"):
        cstats, s_auc, u_ranks = weight_monte_carlo(
            ctx, w_exp, ev_rows, cfg, rng_sens, unit_codes=cm["adm2_code"].to_numpy(),
            pop=cm["pop"].to_numpy(),
            lr_pct=[pct_full[m] for m in cfg["priority"]["hazard_models"]
                    if m not in {f"{f}-exp" for f in cfg["sensitivity"].get("families", ["SAW", "TOPSIS", "PROM"])}],
            cell_area_km2=cell_area,
            unit_names=unit_names)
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
        ranked = rank_units(ind, cfg["priority"]["criteria"], cfg["priority"].get("promethee"))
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
                         "consensus": round(float(r["consensus"]), 6), "rank": int(r["rank"]),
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
