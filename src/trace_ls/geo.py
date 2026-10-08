"""Geodetic and grid utilities (no GDAL/PROJ dependency).

* ``lonlat_to_utm`` implements the transverse Mercator projection with the
  6th-order Krueger series (Karney, 2011), accurate to well below 1 mm inside
  a UTM zone.  The analysis grid exported from Earth Engine is in
  EPSG:32748 (WGS 84 / UTM zone 48S); event coordinates are projected with the
  same parameters so that grid look-ups and distances are metric.
* ``GridIndex`` maps metric coordinates to rows of a regular analysis grid in
  O(1) and supports focal (disk) means for support-matched predictors.
* ``sample_in_disks`` draws area-uniform positions inside reported
  positional-accuracy radii (rho = r * sqrt(U)), restricted to valid cells.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
UTM_K0 = 0.9996


def _kruger_alpha(n: float) -> list[float]:
    n2, n3, n4, n5, n6 = n**2, n**3, n**4, n**5, n**6
    return [
        n / 2 - 2 * n2 / 3 + 5 * n3 / 16 + 41 * n4 / 180 - 127 * n5 / 288 + 7891 * n6 / 37800,
        13 * n2 / 48 - 3 * n3 / 5 + 557 * n4 / 1440 + 281 * n5 / 630 - 1983433 * n6 / 1935360,
        61 * n3 / 240 - 103 * n4 / 140 + 15061 * n5 / 26880 + 167603 * n6 / 181440,
        49561 * n4 / 161280 - 179 * n5 / 168 + 6601661 * n6 / 7257600,
        34729 * n5 / 80640 - 3418889 * n6 / 1995840,
        212378941 * n6 / 319334400,
    ]


def lonlat_to_utm(lon, lat, zone: int = 48, south: bool = True):
    """Project WGS 84 longitude/latitude (degrees) to UTM easting/northing (m)."""
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    a, f = WGS84_A, WGS84_F
    n = f / (2 - f)
    A = a / (1 + n) * (1 + n**2 / 4 + n**4 / 64 + n**6 / 256)
    alpha = _kruger_alpha(n)
    lam0 = np.deg2rad(-183.0 + 6.0 * zone)
    phi = np.deg2rad(lat)
    lam = np.deg2rad(lon) - lam0
    c = 2 * np.sqrt(n) / (1 + n)
    t = np.sinh(np.arctanh(np.sin(phi)) - c * np.arctanh(c * np.sin(phi)))
    xi_p = np.arctan2(t, np.cos(lam))
    eta_p = np.arctanh(np.sin(lam) / np.sqrt(1 + t**2))
    xi = xi_p.copy()
    eta = eta_p.copy()
    for j, al in enumerate(alpha, start=1):
        xi = xi + al * np.sin(2 * j * xi_p) * np.cosh(2 * j * eta_p)
        eta = eta + al * np.cos(2 * j * xi_p) * np.sinh(2 * j * eta_p)
    easting = 500000.0 + UTM_K0 * A * eta
    northing = UTM_K0 * A * xi + (10000000.0 if south else 0.0)
    return easting, northing


def utm_to_lonlat(easting, northing, zone: int = 48, south: bool = True, n_iter: int = 8):
    """Inverse of ``lonlat_to_utm`` by Newton iteration (sub-millimetre)."""
    e = np.asarray(easting, dtype=float)
    nn = np.asarray(northing, dtype=float)
    lat = (nn - (10000000.0 if south else 0.0)) / 110574.0
    lon = (-183.0 + 6.0 * zone) + (e - 500000.0) / (111320.0 * np.cos(np.deg2rad(lat)))
    h = 1e-7
    for _ in range(n_iter):
        e0, n0 = lonlat_to_utm(lon, lat, zone, south)
        e1, n1 = lonlat_to_utm(lon + h, lat, zone, south)
        e2, n2 = lonlat_to_utm(lon, lat + h, zone, south)
        a, b = (e1 - e0) / h, (e2 - e0) / h
        c, d = (n1 - n0) / h, (n2 - n0) / h
        det = a * d - b * c
        de, dn = e - e0, nn - n0
        lon = lon + (d * de - b * dn) / det
        lat = lat + (-c * de + a * dn) / det
    return lon, lat


def haversine_km(lon1, lat1, lon2, lat2):
    r = 6371.0088
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dphi = p2 - p1
    dlam = np.deg2rad(np.asarray(lon2) - np.asarray(lon1))
    h = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


class GridIndex:
    """Index of a regular grid given by cell-centre coordinates (metres)."""

    def __init__(self, x, y, cell_size: float, tol: float = 0.05):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        self.cell = float(cell_size)
        # anchor on the median residual to be robust to tiny float offsets
        fx = (x / self.cell) % 1.0
        fy = (y / self.cell) % 1.0
        self.ox = float(np.median(fx)) * self.cell
        self.oy = float(np.median(fy)) * self.cell
        ix_f = (x - self.ox) / self.cell
        iy_f = (y - self.oy) / self.cell
        ix = np.rint(ix_f).astype(np.int64)
        iy = np.rint(iy_f).astype(np.int64)
        self.regular_max_residual = float(max(np.max(np.abs(ix_f - ix)), np.max(np.abs(iy_f - iy))))
        if self.regular_max_residual > tol:
            raise ValueError(
                f"grid is not regular at {cell_size} m (max residual "
                f"{self.regular_max_residual:.3f} cells); check cell size / CRS")
        self.ix0, self.iy0 = int(ix.min()), int(iy.min())
        self.nx = int(ix.max() - self.ix0 + 1)
        self.ny = int(iy.max() - self.iy0 + 1)
        self.ix = ix - self.ix0
        self.iy = iy - self.iy0
        self.lookup = -np.ones((self.ny, self.nx), dtype=np.int64)
        self.lookup[self.iy, self.ix] = np.arange(len(x))
        dup = np.bincount(self.iy * self.nx + self.ix, minlength=self.nx * self.ny)
        self.n_duplicates = int(np.sum(dup > 1))
        self.n = len(x)
        self.x = x
        self.y = y
        self._tree = None

    def rows_at(self, xq, yq):
        """Row index of the cell containing each query point (-1 if none)."""
        xq = np.asarray(xq, dtype=float)
        yq = np.asarray(yq, dtype=float)
        ix = np.floor((xq - self.ox) / self.cell + 0.5).astype(np.int64) - self.ix0
        iy = np.floor((yq - self.oy) / self.cell + 0.5).astype(np.int64) - self.iy0
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        out = -np.ones(xq.shape, dtype=np.int64)
        out[ok] = self.lookup[iy[ok], ix[ok]]
        return out

    def nearest_rows(self, xq, yq, max_dist: float):
        """Nearest valid cell within ``max_dist`` metres (-1 otherwise)."""
        if self._tree is None:
            self._tree = cKDTree(np.column_stack([self.x, self.y]))
        d, idx = self._tree.query(np.column_stack([np.ravel(xq), np.ravel(yq)]))
        idx = np.where(d <= max_dist, idx, -1)
        return idx.reshape(np.shape(xq)), d.reshape(np.shape(xq))

    def to_raster(self, values, fill=np.nan):
        arr = np.full((self.ny, self.nx), fill, dtype=float)
        arr[self.iy, self.ix] = values
        return arr

    def focal_mean(self, values, radius_m: float):
        """NaN-aware disk mean of ``values`` (one per row) within ``radius_m``."""
        r = radius_m / self.cell
        k = int(np.ceil(r))
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
        kernel = ((xx**2 + yy**2) <= r**2 + 1e-9).astype(float)
        vals = self.to_raster(values)
        mask = np.isfinite(vals).astype(float)
        num = fftconvolve(np.nan_to_num(vals), kernel, mode="same")
        den = fftconvolve(mask, kernel, mode="same")
        with np.errstate(invalid="ignore", divide="ignore"):
            out = num / den
        return out[self.iy, self.ix]


def sample_in_disks(grid: GridIndex, x, y, radius_m, rng: np.random.Generator,
                    n_real: int, max_tries: int = 50):
    """Area-uniform random positions within each disk, mapped to grid rows.

    Returns an array (n_real, n_events) of grid rows.  Draws that fall outside
    the valid grid are re-drawn up to ``max_tries`` times; if still invalid,
    the reported cell is used (and counted in the returned fallback rate).
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    r = np.asarray(radius_m, float)
    n = len(x)
    base = grid.rows_at(x, y)
    out = np.empty((n_real, n), dtype=np.int64)
    todo = np.ones((n_real, n), dtype=bool)
    for _ in range(max_tries):
        k = int(todo.sum())
        if k == 0:
            break
        ii, jj = np.nonzero(todo)
        rho = r[jj] * np.sqrt(rng.random(k))
        theta = 2 * np.pi * rng.random(k)
        rows = grid.rows_at(x[jj] + rho * np.cos(theta), y[jj] + rho * np.sin(theta))
        good = rows >= 0
        out[ii[good], jj[good]] = rows[good]
        todo[ii[good], jj[good]] = False
    fallback = float(todo.mean())
    if todo.any():
        ii, jj = np.nonzero(todo)
        out[ii, jj] = base[jj]
    return out, fallback


def sample_cells_weighted(grid: GridIndex, x, y, radius_m, weights, rng: np.random.Generator,
                          n_real: int):
    """Relocate events to grid cells inside their accuracy disks with probability
    proportional to ``weights`` (e.g. population: events are reported where people
    notice them).  Disks smaller than one cell keep the reported cell.

    Returns an (n_real, n_events) array of grid rows.
    """
    from scipy.spatial import cKDTree
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    r = np.asarray(radius_m, float)
    w = np.clip(np.nan_to_num(np.asarray(weights, float)), 0, None)
    tree = cKDTree(np.column_stack([grid.x, grid.y]))
    base = grid.rows_at(x, y)
    out = np.empty((n_real, len(x)), dtype=np.int64)
    for j in range(len(x)):
        idx = np.asarray(tree.query_ball_point([x[j], y[j]], r[j]), dtype=np.int64)
        if idx.size == 0:
            out[:, j] = base[j] if base[j] >= 0 else tree.query([x[j], y[j]])[1]
            continue
        pj = w[idx] + 1e-12
        pj = pj / pj.sum()
        out[:, j] = rng.choice(idx, size=n_real, p=pj)
    return out
