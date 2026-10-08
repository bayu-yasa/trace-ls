"""SYNTHETIC demonstration data in the same schema as the real inputs.

The generator exists only for tests, tutorials and software benchmarks.  It
creates a West-Java-sized irregular grid with spatially autocorrelated
criteria, 'true' landslide locations drawn from a known logistic process,
two inventories that mimic the NASA GLC / UGLC lineage structure (inherited
coordinates, one-day date shifts, metre-valued accuracy with sentinels) and
an independent regency-level event count table.

No output of this module is a result about West Java.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .geo import utm_to_lonlat

NASA_CATS = {"1km": 14, "5km": 54, "10km": 21, "25km": 11, "50km": 7, "100km": 1, "unknown": 1}
CAT_KM = {"1km": 1, "5km": 5, "10km": 10, "25km": 25, "50km": 50, "100km": 100, "unknown": 25}


def _field(rng, shape, sigma, lo, hi):
    f = gaussian_filter(rng.standard_normal(shape), sigma)
    f = (f - f.min()) / (f.max() - f.min() + 1e-12)
    return lo + (hi - lo) * f


def make_synthetic(out_dir: str | Path, seed: int = 7, cell_m: float = 1000.0,
                   nx: int = 240, ny: int = 120, n_true: int = 300) -> dict:
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    x0, y0 = 690000.0, 9180000.0           # UTM 48S, roughly West Java latitudes
    xs = x0 + (np.arange(nx) + 0.5) * cell_m
    ys = y0 + (np.arange(ny) + 0.5) * cell_m
    XX, YY = np.meshgrid(xs, ys)
    # irregular province-like mask (northern coast is wavy; southern coast too)
    u = (XX - x0) / (nx * cell_m)
    v = (YY - y0) / (ny * cell_m)
    coast_n = 0.92 - 0.06 * np.sin(6 * u) - 0.04 * u
    coast_s = 0.08 + 0.05 * np.sin(9 * u + 1)
    mask = (v < coast_n) & (v > coast_s) & (u > 0.02) & (u < 0.98)
    shape = (ny, nx)
    south = 1 - v
    elev = np.clip(_field(rng, shape, 6, 0, 1800) * (0.35 + 0.9 * south), 0, None)
    slope = np.clip(_field(rng, shape, 3, 0, 1) ** 1.3 * 45 * (0.3 + 0.9 * south), 0, 60)
    rain = 1500 + 1800 * _field(rng, shape, 10, 0, 1) + 900 * south
    r3 = 90 + 0.035 * rain + _field(rng, shape, 5, 0, 60)
    litho = np.digitize(_field(rng, shape, 8, 0, 1), [0.35, 0.7]) + 1.0
    clay = _field(rng, shape, 6, 15, 65)
    # rivers: random meandering lines rasterised, then Euclidean distance
    river = np.zeros(shape, bool)
    for _ in range(14):
        c = rng.uniform(0, nx)
        for r in range(ny):
            c += rng.normal(0, 0.8)
            river[r, int(np.clip(c, 0, nx - 1))] = True
    dist_river = distance_transform_edt(~river) * cell_m
    # land cover fractions (softmax of smooth fields)
    logits = {
        10: 1.5 * south + _field(rng, shape, 5, -1, 1),            # tree
        20: _field(rng, shape, 4, -1.5, 0.5),                       # shrub
        30: _field(rng, shape, 4, -2, 0),                           # grass
        40: 1.2 * (1 - south) + _field(rng, shape, 5, -1, 1),       # cropland
        50: 2.0 * (v > 0.7) + _field(rng, shape, 3, -2.5, 0.5),     # built-up
        60: _field(rng, shape, 3, -4, -1),                          # bare
        80: _field(rng, shape, 3, -5, -2),                          # water
    }
    ex = {k: np.exp(val) for k, val in logits.items()}
    tot = sum(ex.values())
    frac = {k: val / tot for k, val in ex.items()}
    pop = np.exp(_field(rng, shape, 4, 1, 7) + 2.0 * frac[50]) * cell_m**2 / 1e6
    # administrative units: Voronoi of seeds inside the mask
    iy, ix = np.nonzero(mask)
    pick = rng.choice(iy.size, 14, replace=False)
    seeds = np.column_stack([XX[iy[pick], ix[pick]], YY[iy[pick], ix[pick]]])
    d2 = (XX[..., None] - seeds[:, 0]) ** 2 + (YY[..., None] - seeds[:, 1]) ** 2
    adm = np.argmin(d2, axis=-1) + 101
    names = {101 + k: (f"Kota Sintetis {k}" if k in (2, 7, 11) else f"Kabupaten Sintetis {k}")
             for k in range(14)}
    lon, lat = utm_to_lonlat(XX, YY)
    lc_cols = {f"lc_{k}": frac[k] for k in frac}
    grid_all = pd.DataFrame({
        "x_m": XX[mask], "y_m": YY[mask], "lon": lon[mask], "lat": lat[mask],
        "elev_mean": elev[mask], "relief": slope[mask] * 8, "slope_mean": slope[mask],
        "litho_score": litho[mask], "soil_clay": clay[mask], "dist_river": dist_river[mask],
        "pop": pop[mask], "adm2_code": adm[mask],
        **{k: val[mask] for k, val in lc_cols.items()},
        "rain_map": rain[mask], "rain_r3max": r3[mask],
    })
    grid_all.insert(0, "cell_id", [f"c{i:06d}" for i in range(len(grid_all))])
    # ---- true events from a known logistic process
    z = lambda a: (a - a.mean()) / a.std()
    lc_score = (frac[10] * 1 + frac[20] * 2 + frac[30] * 2 + frac[40] * 1 + frac[50] * 1
                + frac[60] * 2) / (1 - frac[80])
    eta = (1.4 * z(slope[mask]) + 0.5 * z(rain[mask]) + 0.4 * z(r3[mask])
           + 0.3 * z(lc_score[mask]) + 0.5 * z(litho[mask]) - 0.4 * z(np.log1p(dist_river[mask])))
    p = np.exp(eta - eta.max())
    p /= p.sum()
    true_rows = rng.choice(len(grid_all), n_true, replace=False, p=p)
    tx = grid_all.x_m.to_numpy()[true_rows] + rng.uniform(-cell_m / 2, cell_m / 2, n_true)
    ty = grid_all.y_m.to_numpy()[true_rows] + rng.uniform(-cell_m / 2, cell_m / 2, n_true)
    days = rng.integers(0, 16 * 365, n_true)
    tdate = pd.Timestamp("2005-01-01") + pd.to_timedelta(days, unit="D")

    def jitter(xa, ya, rkm):
        rho = rkm * 1000 * np.sqrt(rng.random(len(xa)))
        th = 2 * np.pi * rng.random(len(xa))
        return xa + rho * np.cos(th), ya + rho * np.sin(th)

    # ---- NASA-GLC-like source (events 2007-2017)
    in_window = np.flatnonzero((tdate.year >= 2007) & (tdate.year <= 2017))
    nasa_idx = rng.choice(in_window, min(109, in_window.size), replace=False)
    cats = np.repeat(list(NASA_CATS), list(NASA_CATS.values()))[:len(nasa_idx)]
    rng.shuffle(cats)
    rkm = np.array([CAT_KM[c] for c in cats], float)
    rx, ry = jitter(tx[nasa_idx], ty[nasa_idx], np.minimum(rkm, 10))
    rlon, rlat = utm_to_lonlat(rx, ry)
    nasa = pd.DataFrame({
        "event_id": 4000 + np.arange(len(nasa_idx)),
        "event_date": tdate[nasa_idx].strftime("%Y/%m/%d 00:00:00"),
        "event_title": [f"Landslide report {i}" for i in range(len(nasa_idx))],
        "event_description": "synthetic description",
        "location_description": "synthetic village",
        "location_accuracy": cats,
        "landslide_category": rng.choice(["landslide", "mudslide", "rock_fall"], len(nasa_idx)),
        "landslide_trigger": "downpour",
        "fatality_count": rng.poisson(1.0, len(nasa_idx)),
        "injury_count": np.where(rng.random(len(nasa_idx)) < 0.65, np.nan, rng.poisson(1, len(nasa_idx))),
        "longitude": rlon, "latitude": rlat,
    })
    # ---- UGLC-like source: inherits NASA rows + GFLD-like rows
    shift = rng.random(len(nasa)) < 0.156
    d_uglc = pd.to_datetime(nasa.event_date, format="%Y/%m/%d %H:%M:%S") + pd.to_timedelta(shift.astype(int), unit="D")
    uglc_n = pd.DataFrame({
        "UGLC ID": [f"U{i:06d}" for i in range(len(nasa))],
        "SOURCE": "NASA GLC", "OLD ID": nasa.event_id.astype(str),
        "START DATE": d_uglc.dt.strftime("%Y/%m/%d"), "END DATE": "ND",
        "LONGITUDE": nasa.longitude + rng.normal(0, 1e-9, len(nasa)),
        "LATITUDE": nasa.latitude + rng.normal(0, 1e-9, len(nasa)),
        "ACCURACY": rkm * 1000, "TYPE": "Slide", "PHYSICAL FACTORS": "T: rainfall",
        "FATALITIES": nasa.fatality_count, "INJURIES": nasa.injury_count.fillna(-99999),
        "NOTES": "synthetic", "RELIABILITY": 6,
    })
    other = np.setdiff1d(np.arange(n_true), nasa_idx)
    g_idx = rng.choice(other, 70, replace=False)
    dup_of = rng.choice(nasa_idx, 5, replace=False)       # same event, separate report
    gi = np.concatenate([g_idx, dup_of])
    gr = rng.choice([1000, 5000, 10000], len(gi), p=[0.3, 0.5, 0.2]).astype(float)
    gx, gy = jitter(tx[gi], ty[gi], gr / 1000)
    glon, glat = utm_to_lonlat(gx, gy)
    gr[:2] = [0, -99999]                                   # invalid accuracies
    uglc_g = pd.DataFrame({
        "UGLC ID": [f"U{i:06d}" for i in range(len(nasa), len(nasa) + len(gi))],
        "SOURCE": "GFLD", "OLD ID": [f"G{i}" for i in range(len(gi))],
        "START DATE": tdate[gi].strftime("%Y/%m/%d"), "END DATE": "ND",
        "LONGITUDE": glon, "LATITUDE": glat, "ACCURACY": gr, "TYPE": "Slide",
        "PHYSICAL FACTORS": "T: rainfall", "FATALITIES": rng.integers(1, 6, len(gi)),
        "INJURIES": -99999, "NOTES": "synthetic", "RELIABILITY": 7,
    })
    uglc = pd.concat([uglc_n, uglc_g], ignore_index=True)
    # ---- independent regency counts (BPBD-like), Poisson in true intensity
    lam = pd.Series(p * 4000, index=grid_all.index).groupby(grid_all.adm2_code).sum()
    counts = pd.DataFrame({"kabupaten_kota": [names[k] for k in lam.index],
                           "n_events": rng.poisson(lam.to_numpy() + 2)})
    admin = pd.DataFrame({"adm2_code": list(names), "adm2_name": list(names.values())})
    # ---- write (grid split in two parts, as exported from Earth Engine)
    part_a = grid_all.drop(columns=["rain_map", "rain_r3max"])
    part_b = grid_all[["cell_id", "x_m", "y_m", "rain_map", "rain_r3max"]]
    paths = {"grid_a": out / "grid_partA_terrain.csv", "grid_b": out / "grid_partB_rain.csv",
             "admin": out / "admin_units.csv", "nasa": out / "NASA_GLC_WJ_Raw.csv",
             "uglc": out / "UGLC_Java_Raw.csv", "counts": out / "bpbd_landslide_counts.csv"}
    part_a.to_csv(paths["grid_a"], index=False, float_format="%.6f")
    part_b.to_csv(paths["grid_b"], index=False, float_format="%.6f")
    admin.to_csv(paths["admin"], index=False)
    nasa.to_csv(paths["nasa"], index=False)
    uglc.to_csv(paths["uglc"], index=False)
    counts.to_csv(paths["counts"], index=False)
    (out / "README_SYNTHETIC.txt").write_text(
        "SYNTHETIC DATA generated by trace_ls.synthetic for testing only.\n"
        "These files contain no real observations of West Java.\n")
    return {k: str(v) for k, v in paths.items()}
