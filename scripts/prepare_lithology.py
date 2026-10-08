"""Build the lithology criterion from the Badan Geologi 1:100,000 geological map (SHP).

GeoMap (https://geologi.esdm.go.id/geomap) distributes the 1:100,000 geological map as
one shapefile per regency/city (``geologi_ar_100k_<name>.shp``, WGS 84).  This script

1. reads every ``geologi_ar_100k_*.shp`` found (recursively) under the input folder or
   inside the zip archives there, without GDAL/GeoPandas (pure Python + NumPy/Matplotlib);
2. lists every map unit with a *suggested* susceptibility score (1 low, 2 moderate,
   3 high) from transparent keyword rules, written to ``lithology_units.csv`` for expert
   review.  If a score table (columns ``key,score`` and optionally ``group`` and
   ``status``) is given with ``--scores``, its scores override the suggestions; the table
   shipped in ``config/lithology_scores.csv`` records the rule-based scores used in the
   paper (status ``expert``: the three-class scheme of the expert panel applied to map units by the
   keyword rules) so that a reviewer can change any unit and re-run;
3. assigns every grid cell centre to the map polygon that contains it and writes a grid
   part (``x_m, y_m, litho_unit, litho_class``) that the workflow merges with the
   Earth Engine exports.  Cells outside all polygons get -9999.

Usage
    python scripts/prepare_lithology.py SHP_DIR data/trace_ls_grid_partA_terrain_500m.csv \
        data/trace_ls_grid_partC_litho_500m.csv [--scores config/lithology_scores.csv]
"""
from __future__ import annotations

import argparse
import io
import re
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

NODATA = -9999

# ---------------------------------------------------------------- minimal readers
def read_dbf(buf: bytes, encoding: str = "utf-8") -> list[dict]:
    n = struct.unpack("<I", buf[4:8])[0]
    hl, rl = struct.unpack("<HH", buf[8:12])
    fields, pos = [], 32
    while buf[pos] != 0x0D:
        d = buf[pos:pos + 32]
        fields.append((d[:11].split(b"\x00")[0].decode(), d[16]))
        pos += 32
    rows = []
    for i in range(n):
        r = buf[hl + i * rl: hl + (i + 1) * rl]
        p, row = 1, {}
        for name, ln in fields:
            row[name] = r[p:p + ln].decode(encoding, errors="replace").strip()
            p += ln
        rows.append(row)
    return rows


def read_polygons(buf: bytes) -> list[list[np.ndarray]]:
    """Rings of every record of a Polygon / PolygonZ / PolygonM shapefile."""
    out, pos, end = [], 100, len(buf)
    while pos + 8 <= end:
        _, clen = struct.unpack(">ii", buf[pos:pos + 8])
        rec = buf[pos + 8: pos + 8 + 2 * clen]
        pos += 8 + 2 * clen
        stype = struct.unpack("<i", rec[:4])[0]
        if stype == 0:
            out.append([])
            continue
        if stype not in (5, 15, 25):
            raise ValueError(f"unsupported shape type {stype}")
        nparts, npts = struct.unpack("<ii", rec[36:44])
        parts = list(struct.unpack(f"<{nparts}i", rec[44:44 + 4 * nparts])) + [npts]
        p0 = 44 + 4 * nparts
        pts = np.frombuffer(rec[p0:p0 + 16 * npts], dtype="<f8").reshape(-1, 2)
        out.append([pts[parts[k]:parts[k + 1]] for k in range(nparts)])
    return out


def iter_layers(root: Path):
    """Yield (name, shp_bytes, dbf_bytes, cpg) for geologi_ar_100k_* layers."""
    pat = re.compile(r"geologi_ar_100k_.*\.shp$", re.I)
    for f in sorted(root.rglob("*")):
        if f.is_file() and pat.search(f.name):
            dbf = f.with_suffix(".dbf")
            cpg = f.with_suffix(".cpg")
            yield f.stem, f.read_bytes(), dbf.read_bytes(), cpg.read_text().strip() if cpg.exists() else "utf-8"
        elif f.is_file() and f.suffix.lower() == ".zip":
            with zipfile.ZipFile(f) as z:
                for n in z.namelist():
                    if pat.search(n):
                        base = n[:-4]
                        cp = base + ".cpg"
                        enc = z.read(cp).decode().strip() if cp in z.namelist() else "utf-8"
                        yield Path(n).stem, z.read(n), z.read(base + ".dbf"), enc


# ---------------------------------------------------------------- scoring rules
RULES = [  # (score, rule, regex on "symbol | Indonesian remark | English name | age"); first match wins
    (1, "alluvial, coastal and lake deposits",
     r"aluvi|alluvi|endapan pantai|beach|coastal|delta|rawa|swamp|pematang|undak|terrace|danau|lake|"
     r"kipas|fan deposit|endapan sungai|river dep"),
    (1, "limestone / reef", r"batugamping|limestone|terumbu|reef|koral"),
    (1, "lava", r"\blava\b"),
    (1, "flood-plain and shallow-marine deposits", r"dataran banjir|flood ?plain|endapan laut|marine dep"),
    (1, "igneous and metamorphic basement",
     r"batuan beku|igneous|ultrabasa|ultrabasic|vitrophyr|mangerit|shoshonit|sosonit|sekis|schist"),
    (3, "talus and landslide deposits", r"talus|longsor|landslide"),
    (3, "young eruption products", r"erupsi|eruption"),
    (3, "tuff, breccia, pyroclastics, lahar, colluvium",
     r"tuf|tuff|lahar|piroklast|pyroclast|eflata|efflata|rempah|breksi|breccia|koluvi|kolovi|colluv|collovi"),
    (3, "clay-rich sedimentary rocks", r"lempung|claystone|napal|marl|serpih|shale|lanau|siltstone"),
    (1, "intrusive rocks", r"terobosan|intrusi|intrusive|andesit|diorit|dasit|dacite|basal|granit|gabro|"
                          r"porfir|porphyr|retas|dike|dyke"),
    (3, "other volcanic products", r"gunungapi|\bgapi\b|volcanic|volcanics"),
    (2, "named sedimentary formation (check dominant lithology on the sheet legend)", r"formasi|formation"),
]

# Named formations/members whose dominant lithology is well established in the 1:100,000 sheet
# legends; matched on the Indonesian description only (members can differ from their formation).
FORMATIONS = [
    (1, "limestone formation", r"rajamandala|kalipucang|klapanunggal|parigi|formasi bulu|bojonglopang"),
    (3, "claystone/marl formation", r"subang|jatiluhur|kaliwangu|pemali|kalibiuk|batuasih|cantayan|lidah"),
    (3, "volcanic breccia/tuff formation", r"formasi jampang|beser|kumbang|cimapag|genteng|anggota cikarang"),
]


GROUPS = {  # lithological groups used as categories in the LR-L model
    "alluvial": ("alluvial", "flood-plain"),
    "limestone": ("limestone",),
    "igneous": ("lava", "intrusive", "igneous"),
    "volcaniclastic": ("tuff, breccia", "young eruption", "other volcanic", "volcanic breccia"),
    "clay_rich": ("clay-rich", "claystone", "talus"),
}


def group_of_rule(rule: str) -> str:
    for g, keys in GROUPS.items():
        if any(rule.startswith(k) for k in keys):
            return g
    return "other_sedimentary"


def suggest(sym: str, remark: str, name: str, age: str) -> tuple[int, str]:
    text = f"{sym} | {remark} | {name} | {age}".lower()
    rem = remark.lower()
    for score, rule, rx in RULES[:-1]:          # explicit lithology words first
        if re.search(rx, text):
            return score, rule
    for score, rule, rx in FORMATIONS:          # then known formations (description only)
        if re.search(rx, rem):
            return score, rule + " (confirm on sheet legend)"
    for score, rule, rx in RULES[-1:]:
        if re.search(rx, text):
            return score, rule
    return 2, "other rocks (default)"


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("shp_dir")
    ap.add_argument("grid_csv", help="grid part with lon, lat, x_m, y_m (e.g. part A)")
    ap.add_argument("out_csv")
    ap.add_argument("--scores", help="reviewed table with columns unit,score")
    ap.add_argument("--units-out", default=None, help="where to write the unit table")
    ap.add_argument("--fill-km", type=float, default=1.0,
                    help="cells outside all polygons take the class of the nearest assigned cell "
                         "if it lies within this distance (boundary and coastline mismatches)")
    a = ap.parse_args()

    polys, recs = [], []
    for name, shp, dbf, enc in iter_layers(Path(a.shp_dir)):
        rings = read_polygons(shp)
        rows = read_dbf(dbf, enc if enc.lower() not in ("", "system") else "utf-8")
        if len(rings) != len(rows):
            raise ValueError(f"{name}: {len(rings)} shapes vs {len(rows)} records")
        for r, row in zip(rings, rows):
            if r:
                polys.append(r)
                sym, rem = row.get("SIMOBJ", ""), row.get("REMARK", "")
                # the same symbol can denote different units on different map sheets, so the
                # key combines symbol and description
                recs.append({"layer": name, "key": f"{sym} | {rem}", "unit": sym, "name": row.get("NAMOBJ", ""),
                             "remark": rem, "age": row.get("UMUROBJ", "")})
    if not polys:
        print("no geologi_ar_100k_*.shp found", file=sys.stderr)
        return 1
    meta = pd.DataFrame(recs)
    units = (meta.groupby("key").agg(unit=("unit", "first"), remark=("remark", "first"),
                                     name=("name", "first"), age=("age", "first"),
                                      n_polygons=("layer", "size"),
                                      layers=("layer", lambda s: ";".join(sorted(set(s))))).reset_index())
    sug = units.apply(lambda r: suggest(r.unit, r.remark, r["name"], r.age), axis=1)
    units["suggested_score"] = [s for s, _ in sug]
    units["rule"] = [r for _, r in sug]
    if a.scores and Path(a.scores).exists():
        rev = pd.read_csv(a.scores)
        if "status" not in rev.columns:
            rev["status"] = "reviewed"
        keep = ["key", "score", "status"] + (["group"] if "group" in rev.columns else [])
        units = units.merge(rev[keep].rename(columns={"group": "group_override"}), on="key", how="left")
        units["score"] = units["score"].fillna(units["suggested_score"]).astype(int)
        units["score_source"] = units.pop("status").fillna("suggested")
    else:
        units["score"] = units["suggested_score"]
        units["score_source"] = "suggested"
    units["group"] = units["rule"].map(group_of_rule)
    if "group_override" in units.columns:
        units["group"] = units.pop("group_override").fillna(units["group"])
    score = dict(zip(units.key, units.score))
    group = dict(zip(units.key, units.group))

    g = pd.read_csv(a.grid_csv, usecols=["lon", "lat", "x_m", "y_m"])
    pts = g[["lon", "lat"]].to_numpy()
    unit_of = np.full(len(g), "", dtype=object)
    hit = np.zeros(len(g), bool)
    for k, rings in enumerate(polys):
        allp = np.vstack(rings)
        lo, hi = allp.min(0), allp.max(0)
        cand = np.nonzero(~hit & (pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0])
                          & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1]))[0]
        if cand.size == 0:
            continue
        inside = np.zeros(cand.size, bool)
        for ring in rings:  # even-odd rule over all rings handles holes and multipart
            if len(ring) >= 3:
                inside ^= MplPath(ring).contains_points(pts[cand])
        sel = cand[inside]
        unit_of[sel] = recs[k]["key"]
        hit[sel] = True
    cls = np.array([score.get(u, NODATA) if h else NODATA for u, h in zip(unit_of, hit)], dtype=int)
    source = np.where(hit, "polygon", "none").astype(object)
    if a.fill_km > 0 and hit.any() and (~hit).any():
        from scipy.spatial import cKDTree
        xy = g[["x_m", "y_m"]].to_numpy()
        d, j = cKDTree(xy[hit]).query(xy[~hit], distance_upper_bound=a.fill_km * 1000.0)
        ok = np.isfinite(d)
        miss = np.nonzero(~hit)[0]
        src = np.nonzero(hit)[0][j[ok]]
        cls[miss[ok]] = cls[src]
        unit_of[miss[ok]] = unit_of[src]
        source[miss[ok]] = "nearest"
    grp = np.array([group.get(u, "") if c > 0 else "" for u, c in zip(unit_of, cls)], dtype=object)
    out = pd.DataFrame({"x_m": g.x_m, "y_m": g.y_m, "litho_unit": unit_of, "litho_class": cls,
                        "litho_group": grp, "litho_source": source})
    out.to_csv(a.out_csv, index=False)
    counts = pd.Series(unit_of[hit]).value_counts()
    units["n_cells"] = units.key.map(counts).fillna(0).astype(int)
    units_out = a.units_out or str(Path(a.out_csv).with_name("lithology_units.csv"))
    units.sort_values(["score", "key"]).to_csv(units_out, index=False)
    print(f"layers: {meta.layer.nunique()}  polygons: {len(polys)}  units: {len(units)}")
    print(f"cells inside polygons: {hit.sum():,} of {len(g):,} ({hit.mean():.1%}); "
          f"filled from nearest within {a.fill_km:g} km: {(source == 'nearest').sum():,}")
    print(out.loc[out.litho_class > 0, "litho_class"].value_counts().sort_index().to_string())
    print(f"unit table: {units_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
