"""Unit tests for TRACE-LS core components (run: python -m unittest discover -s tests)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from trace_ls.geo import GridIndex, lonlat_to_utm, sample_in_disks, utm_to_lonlat
from trace_ls.ledger import Ledger, verify_ledger, verify_unit_proof
from trace_ls.mcdm import (Promethee, Topsis, minmax_normalise, percentile_rank, saw,
                           unicriterion_net_flow, unicriterion_net_flow_naive)
from trace_ls.merkle import MerkleTree, record_to_leaf, verify_proof
from trace_ls.weights import critic_weights, dirichlet_draws, entropy_weights, lr_weights


def snyder_utm(lon, lat, zone=48, south=True):
    """Independent USGS (Snyder 1987) series for cross-checking the Krueger series."""
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    phi = np.deg2rad(lat)
    lam = np.deg2rad(lon - (-183 + 6 * zone))
    N = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    T = np.tan(phi) ** 2
    C = ep2 * np.cos(phi) ** 2
    A = lam * np.cos(phi)
    e4, e6 = e2 ** 2, e2 ** 3
    M = a * ((1 - e2 / 4 - 3 * e4 / 64 - 5 * e6 / 256) * phi
             - (3 * e2 / 8 + 3 * e4 / 32 + 45 * e6 / 1024) * np.sin(2 * phi)
             + (15 * e4 / 256 + 45 * e6 / 1024) * np.sin(4 * phi)
             - (35 * e6 / 3072) * np.sin(6 * phi))
    x = k0 * N * (A + (1 - T + C) * A ** 3 / 6
                  + (5 - 18 * T + T ** 2 + 72 * C - 58 * ep2) * A ** 5 / 120)
    y = k0 * (M + N * np.tan(phi) * (A ** 2 / 2 + (5 - T + 9 * C + 4 * C ** 2) * A ** 4 / 24
                                     + (61 - 58 * T + T ** 2 + 600 * C - 330 * ep2) * A ** 6 / 720))
    return 500000 + x, (10000000 if south else 0) + y


class TestGeo(unittest.TestCase):
    def test_central_meridian_equator(self):
        e, n = lonlat_to_utm(105.0, 0.0)
        self.assertAlmostEqual(float(e), 500000.0, places=6)
        self.assertAlmostEqual(float(n), 10000000.0, places=6)

    def test_against_snyder(self):
        lon = np.array([106.4, 107.0, 107.6, 108.2, 108.8])
        lat = np.array([-6.0, -6.5, -6.9, -7.3, -7.8])
        e1, n1 = lonlat_to_utm(lon, lat)
        e2, n2 = snyder_utm(lon, lat)
        self.assertLess(np.max(np.abs(e1 - e2)), 0.02)
        self.assertLess(np.max(np.abs(n1 - n2)), 0.02)

    def test_inverse_roundtrip(self):
        lon = np.array([106.4, 107.6, 108.8])
        lat = np.array([-6.0, -6.9, -7.8])
        e, n = lonlat_to_utm(lon, lat)
        lo, la = utm_to_lonlat(e, n)
        self.assertLess(np.max(np.abs(lo - lon)), 1e-9)
        self.assertLess(np.max(np.abs(la - lat)), 1e-9)

    def test_grid_index_and_disks(self):
        xs, ys = np.meshgrid(np.arange(20) * 500.0 + 250, np.arange(10) * 500.0 + 250)
        g = GridIndex(xs.ravel(), ys.ravel(), 500)
        rows = g.rows_at(xs.ravel() + 100, ys.ravel() - 100)
        np.testing.assert_array_equal(rows, np.arange(xs.size))
        self.assertEqual(g.rows_at(np.array([-5000.0]), np.array([0.0]))[0], -1)
        fm = g.focal_mean(np.full(xs.size, 3.0), 1200)
        np.testing.assert_allclose(fm, 3.0)
        rng = np.random.default_rng(0)
        r, fb = sample_in_disks(g, np.array([5000.0]), np.array([2500.0]), np.array([1000.0]), rng, 500)
        d = np.hypot(g.x[r[:, 0]] - 5000.0, g.y[r[:, 0]] - 2500.0)
        self.assertLessEqual(d.max(), 1000.0 + 500 * np.sqrt(2) / 2 + 1e-6)
        self.assertEqual(fb, 0.0)


class TestMCDM(unittest.TestCase):
    def test_promethee_fast_equals_naive(self):
        rng = np.random.default_rng(1)
        for n in (2, 3, 17, 200):
            for q, p in ((0.0, 0.0), (0.0, 0.5), (0.1, 0.8), (0.3, 0.3)):
                x = rng.normal(size=n)
                for d in ("benefit", "cost"):
                    a = unicriterion_net_flow(x, q, p, d)
                    b = unicriterion_net_flow_naive(x, q, p, d)
                    np.testing.assert_allclose(a, b, atol=1e-10)

    def test_promethee_ties(self):
        x = np.array([1, 1, 2, 2, 2, 5, 5, 0], float)
        for q, p in ((0, 0), (0, 1), (1, 3)):
            np.testing.assert_allclose(unicriterion_net_flow(x, q, p),
                                       unicriterion_net_flow_naive(x, q, p), atol=1e-12)

    def test_net_flows_sum_to_zero(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(300, 4))
        P = Promethee(X, ["benefit", "cost", "benefit", "benefit"], [0.1] * 4, [1.0] * 4)
        self.assertAlmostEqual(float(P.net_flow([0.25] * 4).sum()), 0.0, places=8)

    def test_dominance(self):
        X = np.array([[1, 1, 5], [2, 2, 4], [0, 0, 9]], float)  # row 1 dominates row 0
        dirs = ["benefit", "benefit", "cost"]
        w = [0.4, 0.4, 0.2]
        s = saw(minmax_normalise(X, dirs, 0, 100), w)
        t = Topsis(X, dirs).closeness(w)
        self.assertGreater(s[1], s[0])
        self.assertGreater(t[1], t[0])

    def test_percentile_rank(self):
        p = percentile_rank([3, 1, 2, 2])
        np.testing.assert_allclose(p, [0.875, 0.125, 0.5, 0.5])


class TestWeights(unittest.TestCase):
    def test_sum_to_one(self):
        rng = np.random.default_rng(3)
        R = rng.random((500, 5))
        for w in (entropy_weights(R), critic_weights(R)):
            self.assertAlmostEqual(float(w.sum()), 1.0)
            self.assertTrue((w >= 0).all())

    def test_lr_weights_direction(self):
        w = lr_weights(np.array([1.0, -0.5, 0.5]), ["benefit", "benefit", "cost"])
        np.testing.assert_allclose(w, [1.0, 0.0, 0.0])

    def test_dirichlet_mean(self):
        rng = np.random.default_rng(4)
        c = np.array([0.5, 0.3, 0.2])
        W = dirichlet_draws(c, 50, 20000, rng)
        np.testing.assert_allclose(W.mean(axis=0), c, atol=0.005)


class TestMerkle(unittest.TestCase):
    def test_all_proofs(self):
        for n in (1, 2, 3, 5, 8, 13, 33):
            recs = [{"id": i, "v": i * 0.5} for i in range(n)]
            t = MerkleTree.from_records(recs)
            for i in range(n):
                self.assertTrue(verify_proof(record_to_leaf(recs[i]), t.proof(i), t.root))
            if n > 1:
                bad = dict(recs[0], v=-1)
                self.assertFalse(verify_proof(record_to_leaf(bad), t.proof(0), t.root))

    def test_domain_separation(self):
        recs = [{"a": 1}, {"a": 2}]
        t = MerkleTree.from_records(recs)
        # an internal node presented as a leaf must not verify
        fake_leaf = t.levels[0][0] + t.levels[0][1]
        self.assertFalse(verify_proof(fake_leaf, [], t.root))


class TestLedger(unittest.TestCase):
    def test_append_verify_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            f = d / "a.csv"
            f.write_text("x,y\n1,2\n")
            led = Ledger(d / "ledger.jsonl", d)
            led.genesis({"test": True})
            led.append("step1", params={"k": 1}, inputs=[led.artefact(f)])
            led.append("step2", params={"k": 2})
            rep = verify_ledger(d / "ledger.jsonl", d, expected_head=led.head)
            self.assertTrue(rep["ok"])
            f.write_text("x,y\n1,3\n")
            rep = verify_ledger(d / "ledger.jsonl", d)
            self.assertFalse(rep["ok"])
            self.assertEqual(rep["first_bad_block"], 1)
            f.write_text("x,y\n1,2\n")
            lines = (d / "ledger.jsonl").read_text().splitlines()
            b = json.loads(lines[1])
            b["params"]["k"] = 99
            lines[1] = json.dumps(b)
            (d / "ledger.jsonl").write_text("\n".join(lines) + "\n")
            rep = verify_ledger(d / "ledger.jsonl", d)
            self.assertFalse(rep["chain_ok"])

    def test_unit_proof(self):
        recs = [{"unit": i, "score": i / 10} for i in range(7)]
        t = MerkleTree.from_records(recs)
        doc = {"unit": 3, "record": recs[3], "proof": t.proof(3), "root": t.root}
        self.assertTrue(verify_unit_proof(doc)["ok"])
        doc["record"] = dict(recs[3], score=0.99)
        self.assertFalse(verify_unit_proof(doc)["ok"])


if __name__ == "__main__":
    unittest.main()
