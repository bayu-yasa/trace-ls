"""Landslide inventory harmonisation, lineage audit and de-duplication.

Sources are read through *adapters* that map source-specific columns to a
canonical schema.  Records that share a documented lineage (e.g. a NASA GLC
``event_id`` repeated as ``OLD ID`` in the UGLC) are merged, and the field
changes between ancestor and descendant are audited (coordinate separation,
date offset, accuracy metadata).  Remaining records are screened for
spatio-temporal near-duplicates using the reported positional-accuracy radii.
Every merge decision is written to a table that is hashed into the ledger.
"""
from __future__ import annotations

import re
from typing import Optional

import numpy as np
import pandas as pd

from .geo import haversine_km

CANONICAL = ["source", "source_id", "old_id", "source_ref", "date", "date_end", "lon", "lat",
             "accuracy_km", "type", "trigger", "fatalities", "injuries", "text", "reliability"]

NASA_ACCURACY_KM = {"exact": 0.25, "1km": 1, "5km": 5, "10km": 10, "25km": 25, "50km": 50,
                    "100km": 100, "250km": 250}

CANDIDATES = {
    "nasa_glc": {
        "source_id": ["event_id", "id"],
        "date": ["event_date", "date"],
        "lon": ["longitude", "lon"],
        "lat": ["latitude", "lat"],
        "accuracy_cat": ["location_accuracy"],
        "type": ["landslide_category"],
        "trigger": ["landslide_trigger"],
        "fatalities": ["fatality_count", "fatalities"],
        "injuries": ["injury_count", "injuries"],
        "text": ["event_title", "event_description", "location_description"],
    },
    "uglc": {
        "source_id": ["uglc id", "uglc_id", "uglc reference", "uglc_ref", "id", "uglc"],
        "old_id": ["old id", "old_id", "source id", "source_id"],
        "source_ref": ["old dataset", "old_dataset", "source", "source reference", "source_reference",
                       "dataset", "source name", "source_name", "catalogue", "catalog"],
        "date": ["start date", "start_date", "date", "event date"],
        "date_end": ["end date", "end_date"],
        "lon": ["longitude", "lon", "long", "x", "derived_longitude"],
        "lat": ["latitude", "lat", "y", "derived_latitude"],
        "accuracy_m": ["accuracy", "accuracy (m)", "accuracy_m", "spatial accuracy"],
        "type": ["type"],
        "trigger": ["physical factors", "physical_factors", "trigger"],
        "fatalities": ["fatalities", "fatality", "deaths", "fatality_count"],
        "injuries": ["injuries", "injured", "injury_count"],
        "text": ["notes", "note", "information", "notes and information"],
        "reliability": ["reliability"],
    },
}


def _find(columns, names):
    low = {c.lower().strip(): c for c in columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


def _num(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s.replace({"ND": np.nan, "nd": np.nan, "": np.nan}), errors="coerce")
    return s.where(s > -9998.5)  # sentinel values -9999 / -99999 -> missing


def _date(s: pd.Series) -> pd.Series:
    s = s.replace({"ND": np.nan, "nd": np.nan})
    try:
        out = pd.to_datetime(s, errors="coerce", format="mixed")
    except (TypeError, ValueError):  # pandas < 2.0
        out = pd.to_datetime(s, errors="coerce")
    if getattr(out.dt, "tz", None) is not None:
        out = out.dt.tz_localize(None)
    return out.dt.normalize()


def read_source(spec: dict, unknown_accuracy_km: float = 25.0) -> tuple[pd.DataFrame, dict]:
    """Read one inventory source into the canonical schema."""
    path = spec["path"]
    if str(path).lower().endswith((".xlsx", ".xls")):
        raw = pd.read_excel(path, sheet_name=spec.get("sheet", 0))
    else:
        raw = pd.read_csv(path, low_memory=False)
    flt = spec.get("filter")
    if flt:  # e.g. {column: DERIVED_PROVINCE, equals: ["West Java"]}
        col = _find(raw.columns, [flt["column"]])
        if col is None:
            raise KeyError(f"filter column {flt['column']!r} not found in {spec['name']}")
        vals = flt["equals"] if isinstance(flt["equals"], list) else [flt["equals"]]
        n0 = len(raw)
        raw = raw[raw[col].astype(str).isin([str(v) for v in vals])].reset_index(drop=True)
        filter_note = {"filter": f"{col} in {vals}", "n_before_filter": int(n0)}
    else:
        filter_note = {}
    adapter = spec.get("adapter", "generic")
    cand = dict(CANDIDATES.get(adapter, {}))
    for k, v in (spec.get("columns") or {}).items():  # explicit overrides
        cand[k] = [v] if isinstance(v, str) else list(v)
    out = pd.DataFrame(index=raw.index)
    found, notes = {}, {}
    for key, names in cand.items():
        if key == "text":
            cols = [c for c in (_find(raw.columns, [n]) for n in names) if c]
            found[key] = cols
            out["text"] = raw[cols].fillna("").astype(str).agg(" ".join, axis=1) if cols else ""
            continue
        col = _find(raw.columns, names)
        found[key] = col
        if col is None:
            continue
        if key in ("date", "date_end"):
            out[key] = _date(raw[col])
        elif key in ("lon", "lat", "fatalities", "injuries", "reliability"):
            out[key] = _num(raw[col])
        elif key == "accuracy_m":
            acc = _num(raw[col])
            bad = ~(acc > 0)
            notes["accuracy_imputed"] = int(bad.sum())
            med = float(acc[~bad].median()) if (~bad).any() else unknown_accuracy_km * 1000
            notes["accuracy_impute_value_km"] = med / 1000.0
            out["accuracy_km"] = acc.where(~bad, med) / 1000.0
        elif key == "accuracy_cat":
            cat = raw[col].astype(str).str.lower().str.replace(" ", "", regex=False)
            km = cat.map(NASA_ACCURACY_KM)
            notes["accuracy_unknown"] = int(km.isna().sum())
            out["accuracy_km"] = km.fillna(unknown_accuracy_km).astype(float)
        elif key == "accuracy_km":
            out["accuracy_km"] = _num(raw[col])
        else:
            out[key] = raw[col].astype(str).where(raw[col].notna())
    required = ["lon", "lat", "date"]
    missing = [k for k in required if k not in out.columns]
    if missing:
        raise KeyError(
            f"source {spec['name']!r}: could not find columns for {missing}. "
            f"Available columns: {list(raw.columns)}. Add a 'columns:' mapping in the config.")
    if "accuracy_km" not in out.columns:
        out["accuracy_km"] = unknown_accuracy_km
        notes["accuracy_missing_all"] = True
    if "source_id" not in out.columns:
        out["source_id"] = raw.index.astype(str)
    for c in CANONICAL:
        if c not in out.columns:
            out[c] = np.nan
    out["source"] = spec["name"]
    out["source_id"] = out["source_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    if out["old_id"].notna().any():
        out["old_id"] = out["old_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    notes.update({"n_raw": int(len(raw)), "columns_used": found, **filter_note})
    return out[CANONICAL].copy(), notes


def link_lineage(child: pd.DataFrame, parent: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """Pairs (child_idx, parent_idx) whose identifiers document a lineage."""
    c = child.copy()
    if rule.get("child_source_regex") and c["source_ref"].notna().any():
        pat = re.compile(rule["child_source_regex"], re.IGNORECASE)
        c = c[c["source_ref"].astype(str).str.contains(pat)]
    cf, pf = rule.get("child_field", "old_id"), rule.get("parent_field", "source_id")
    left = c[[cf]].dropna().reset_index().rename(columns={"index": "child_idx", cf: "key"})
    right = parent[[pf]].dropna().reset_index().rename(columns={"index": "parent_idx", pf: "key"})
    left["key"] = left["key"].astype(str)
    right["key"] = right["key"].astype(str)
    return left.merge(right, on="key", how="inner")


class _UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def harmonise(sources: list[pd.DataFrame], lineage_rules: list[dict], cfg: dict) -> dict:
    """Merge sources, audit lineage, flag/merge near-duplicates.

    Returns dict with ``events`` (one row per retained event), ``linked``
    (lineage audit table), ``decisions`` (all merge decisions) and ``audit``.
    """
    by_name = {s["source"].iloc[0]: s for s in sources if len(s)}
    allrec = pd.concat(sources, ignore_index=True)
    allrec["rec"] = np.arange(len(allrec))
    offsets, start = {}, 0
    for s in sources:
        if len(s):
            offsets[s["source"].iloc[0]] = start
            start += len(s)
    uf = _UnionFind(len(allrec))
    decisions, linked_rows = [], []
    floor_km = float(cfg.get("min_accuracy_km", 0.25))
    allrec["accuracy_km"] = allrec["accuracy_km"].clip(lower=floor_km)

    # 1) documented lineage
    for rule in lineage_rules:
        ch, pa = rule["child"], rule["parent"]
        if ch not in by_name or pa not in by_name:
            continue
        pairs = link_lineage(by_name[ch], by_name[pa], rule)
        for _, r in pairs.iterrows():
            i = offsets[ch] + int(r["child_idx"])
            j = offsets[pa] + int(r["parent_idx"])
            a, b = allrec.iloc[i], allrec.iloc[j]
            sep_km = float(haversine_km(a.lon, a.lat, b.lon, b.lat))
            dt = (a.date - b.date).days if pd.notna(a.date) and pd.notna(b.date) else np.nan
            linked_rows.append({"key": r["key"], "child_source": ch, "parent_source": pa,
                                "child_rec": i, "parent_rec": j,
                                "separation_m": sep_km * 1000.0, "date_offset_days": dt,
                                "child_accuracy_km": a.accuracy_km,
                                "parent_accuracy_km": b.accuracy_km})
            uf.union(i, j)
            decisions.append({"rule": "lineage_id", "rec_a": i, "rec_b": j,
                              "key": r["key"], "distance_km": sep_km, "dt_days": dt,
                              "action": "merge"})
    linked = pd.DataFrame(linked_rows)

    # 2) spatio-temporal near-duplicates among lineage clusters.
    #    scope "cross_catalogue" (default) only pairs clusters that come from
    #    different original catalogues (e.g. NASA/COOLR vs GFLD): records of the
    #    same catalogue on the same day are usually distinct failures of one storm.
    dt_max = float(cfg.get("near_duplicate_days", 1))
    action = cfg.get("near_duplicate_action", "merge")
    scope = cfg.get("near_duplicate_scope", "cross_catalogue")
    fam_rules = cfg.get("catalogue_families", {"NASA_COOLR": "NASA|COOLR|Cooperative Open Online",
                                                "GFLD": "fatal"})

    def family(row):
        txt = f"{row['source']} {row['source_ref'] if pd.notna(row['source_ref']) else ''}"
        for fam, pat in fam_rules.items():
            if re.search(pat, txt, re.IGNORECASE):
                return fam
        return str(row["source"])

    allrec["family"] = allrec.apply(family, axis=1)
    clus_fam = {}
    for i in range(len(allrec)):
        clus_fam.setdefault(uf.find(i), set()).add(allrec["family"].iloc[i])
    reps = sorted({uf.find(i) for i in range(len(allrec))})
    R = allrec.iloc[reps].reset_index(drop=True)
    R_fam = [clus_fam[r] for r in reps]
    near = 0
    pairs = []
    if len(R) > 1:
        lon, lat = R.lon.to_numpy(), R.lat.to_numpy()
        dates = R.date.to_numpy("datetime64[D]")
        acc = R.accuracy_km.to_numpy()
        for a in range(len(R)):
            if pd.isna(R.date[a]):
                continue
            dd = np.abs((dates[a + 1:] - dates[a]).astype("timedelta64[D]").astype(float))
            cand = np.nonzero(dd <= dt_max)[0] + a + 1
            if cand.size == 0:
                continue
            dist = haversine_km(lon[a], lat[a], lon[cand], lat[cand])
            scale = np.maximum(np.sqrt(acc[a] ** 2 + acc[cand] ** 2), floor_km)
            for k in np.nonzero(dist <= scale)[0]:
                b = cand[k]
                if scope == "cross_catalogue" and R_fam[a] & R_fam[b]:
                    continue
                pairs.append((float(dist[k] / scale[k]), a, int(b), float(dist[k]),
                              float(dd[b - a - 1])))
        # one-to-one matching: closest pairs first (relative to the combined
        # radius), each cluster is matched at most once, so a single report
        # cannot chain several distinct failures of the same storm together
        matched = set()
        for ratio, a, b, dkm, ddays in sorted(pairs):
            if a in matched or b in matched:
                decisions.append({"rule": "spatiotemporal", "rec_a": int(R.rec[a]), "rec_b": int(R.rec[b]),
                                  "key": "", "distance_km": dkm, "dt_days": ddays,
                                  "action": "kept_separate_already_matched"})
                continue
            matched.update((a, b))
            near += 1
            decisions.append({"rule": "spatiotemporal", "rec_a": int(R.rec[a]), "rec_b": int(R.rec[b]),
                              "key": "", "distance_km": dkm, "dt_days": ddays, "action": action})
            if action == "merge":
                uf.union(int(R.rec[a]), int(R.rec[b]))

    # 3) build retained events: representative = smallest accuracy radius,
    #    ties -> earliest source in config order, then lowest record number
    allrec["cluster"] = [uf.find(i) for i in range(len(allrec))]
    order = {s["source"].iloc[0]: k for k, s in enumerate(sources) if len(s)}
    allrec["_src_order"] = allrec["source"].map(order)
    allrec = allrec.sort_values(["cluster", "accuracy_km", "_src_order", "rec"])
    rows = []
    for cl, g in allrec.groupby("cluster", sort=True):
        rep = g.iloc[0]
        rows.append({
            "event_uid": f"EV{cl:05d}",
            "n_records": len(g),
            "sources": "|".join(sorted(set(g.source))),
            "record_ids": "|".join(f"{s}:{i}" for s, i in zip(g.source, g.source_id)),
            "date": g.date.min(),
            "lon": rep.lon, "lat": rep.lat, "accuracy_km": rep.accuracy_km,
            "type": rep.type, "trigger": rep.trigger,
            "fatalities": g.fatalities.max(), "injuries": g.injuries.max(),
        })
    events = pd.DataFrame(rows)
    audit = {
        "n_records_total": int(len(allrec)),
        "n_records_by_source": {k: int(len(v)) for k, v in by_name.items()},
        "n_lineage_links": int(len(linked)),
        "n_spatiotemporal_pairs": int(near),
        "near_duplicate_action": action,
        "near_duplicate_scope": scope,
        "n_records_by_family": {k: int(v) for k, v in allrec["family"].value_counts().items()},
        "n_events_retained": int(len(events)),
    }
    if len(linked):
        sep = linked.separation_m
        audit["lineage_separation_m"] = {"max": float(sep.max()), "median": float(sep.median()),
                                         "n_below_1m": int((sep < 1).sum())}
        vc = linked.date_offset_days.value_counts(dropna=False).sort_index()
        audit["lineage_date_offset_counts"] = {str(k): int(v) for k, v in vc.items()}
    audit["accuracy_km_quantiles"] = {str(q): float(events.accuracy_km.quantile(q))
                                      for q in (0.25, 0.5, 0.75)} if len(events) else {}
    audit["accuracy_km_counts"] = {str(k): int(v) for k, v in
                                   events.accuracy_km.round(2).value_counts().sort_index().items()}
    return {"events": events, "linked": linked, "decisions": pd.DataFrame(decisions),
            "audit": audit}


def filter_events(events: pd.DataFrame, year_min: Optional[int], year_max: Optional[int]):
    keep = events.date.notna()
    if year_min is not None:
        keep &= events.date.dt.year >= year_min
    if year_max is not None:
        keep &= events.date.dt.year <= year_max
    return events[keep].reset_index(drop=True), int((~keep).sum())
