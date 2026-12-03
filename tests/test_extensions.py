"""Tests for canonical hashing, PROV export, proofs, statistics and the JavaScript verifier."""
import json
import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from trace_ls.hashing import canonical_json, sha256_json
from trace_ls.ledger import Ledger, verify_unit_proof
from trace_ls.mcdm import (percentile_rank, unicriterion_net_flow, unicriterion_net_flow_chunked)
from trace_ls.merkle import MerkleTree
from trace_ls.priority import poisson_glm
from trace_ls.provenance import check_prov_json, export_prov
from trace_ls.validation import _block_ids, area_auc, assign_folds, two_stage

ROOT = Path(__file__).resolve().parents[1]


class TestCanonicalJSON(unittest.TestCase):
    """RFC 8785 (JCS) vectors: key order by UTF-16 code units, ECMAScript numbers."""

    def test_rfc8785_numbers(self):
        cases = {0.0: "0", -0.0: "0", 1.0: "1", 1e21: "1e+21", 1e-7: "1e-7", 123456789012345680000.0:
                 "123456789012345680000", 0.000001: "0.000001", 4.5: "4.5", 1e20: "100000000000000000000",
                 -1.5e-9: "-1.5e-9", 5e-324: "5e-324", 1.7976931348623157e308: "1.7976931348623157e+308"}
        for x, s in cases.items():
            self.assertEqual(canonical_json(x), s, x)

    def test_key_order_and_strings(self):
        obj = {"€": 1, "\r": 2, "דּ": 3, "1": 4, "\U0001f600": 5, "\u0080": 6, "ö": 7}
        # RFC 8785 section 3.2.3 example ordering (UTF-16 code units)
        expected_keys = ["\r", "1", "\u0080", "ö", "€", "\U0001f600", "דּ"]
        out = canonical_json(obj)
        order = [k for k, _ in json.loads(out, object_pairs_hook=list)]
        self.assertEqual(order, expected_keys)
        self.assertEqual(canonical_json({"b": [1, True, None], "a": "xé"}), '{"a":"xé","b":[1,true,null]}')

    def test_numpy_and_nonfinite(self):
        self.assertEqual(canonical_json({"a": np.float64(2.0), "b": np.int64(3)}), '{"a":2,"b":3}')
        # JSON has no NaN/Infinity: they are committed explicitly as null
        self.assertEqual(canonical_json({"a": float("nan"), "b": float("inf")}), '{"a":null,"b":null}')

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_matches_javascript(self):
        rng = np.random.default_rng(7)
        vals = np.concatenate([rng.normal(size=200) * 10.0 ** rng.integers(-12, 22, 200),
                               rng.integers(-10**15, 10**15, 50).astype(float)])
        obj = {"v": [float(v) for v in vals], "z": {"é": 1, "a": [0.1, 0.2]}}
        py = canonical_json(obj)
        js = subprocess.run(["node", "-e", "const c=require(process.argv[1]).canonical;"
                             "let s='';process.stdin.on('data',d=>s+=d).on('end',()=>process.stdout.write(c(JSON.parse(s))));",
                             str(ROOT / "verifier" / "verify-core.js")],
                            input=json.dumps(obj), capture_output=True, text=True, encoding="utf-8", check=True).stdout
        self.assertEqual(py, js)


class TestStatistics(unittest.TestCase):
    def test_baseline_keeps_own_class_scores(self):
        """B0 uses the proposal land-cover scores even if the MCDA criterion uses another scheme."""
        import pandas as pd
        from trace_ls.criteria import CriteriaSet, proposal_class_scores
        grid = pd.DataFrame({"lc_10": [1.0, 0.0], "lc_50": [0.0, 1.0]})
        X = np.array([[1.0], [5.0]])                     # criterion: expert scores (forest 1, built-up 5)
        crit = CriteriaSet(X=X, ids=["landcover"], directions=["benefit"], labels=["lc"],
                           valid=np.ones(2, bool), notes={})
        cfg = {"proposal_scheme": {"weights": {"landcover": 1.0}, "max_scores": {"landcover": 2},
                                   "class_scores": {"landcover": {"scores": {10: 1, 50: 1}}}}}
        b0, used, w = proposal_class_scores(grid, crit, cfg)
        np.testing.assert_allclose(b0, [1.0, 1.0])       # proposal: forest and built-up both score 1/1
        del cfg["proposal_scheme"]["class_scores"]
        b0, _, _ = proposal_class_scores(grid, crit, cfg)
        np.testing.assert_allclose(b0, [0.5, 2.5])       # without it, the criterion column is used

    def test_weighted_percentile(self):
        from trace_ls.mcdm import weighted_percentile_rank
        rng = np.random.default_rng(17)
        s = np.round(rng.normal(size=500), 1)
        np.testing.assert_allclose(weighted_percentile_rank(s, np.ones(500)), percentile_rank(s), atol=1e-12)
        w = rng.random(500)
        wp = weighted_percentile_rank(s, w)
        i = 7                                   # brute force for one cell
        ref = (w[s < s[i]].sum() + 0.5 * w[s == s[i]].sum()) / w.sum()
        self.assertAlmostEqual(wp[i], ref, places=12)

    def test_chunked_equals_exact(self):
        rng = np.random.default_rng(11)
        x = np.round(rng.normal(size=3001), 2)            # many ties
        for q, p in ((0.0, 0.0), (0.0, 0.5), (0.05, 0.3)):
            for d in ("benefit", "cost"):
                np.testing.assert_allclose(unicriterion_net_flow_chunked(x, q, p, d, chunk=257),
                                           unicriterion_net_flow(x, q, p, d), atol=1e-10)

    def test_area_auc_is_roc_auc(self):
        """Eq. 10: mean percentile of event cells = ROC AUC of events against all cells."""
        rng = np.random.default_rng(12)
        s = np.round(rng.normal(size=4000), 1)
        ev = rng.choice(4000, 300, replace=False)
        auc_area, _ = area_auc(percentile_rank(s)[ev], 0.2)
        lower = (s[None, :] < s[ev, None]).sum(1)
        ties = (s[None, :] == s[ev, None]).sum(1)
        roc = float(((lower + 0.5 * ties) / s.size).mean())
        self.assertAlmostEqual(auc_area, roc, places=12)

    def test_poisson_glm_recovers_coefficients(self):
        rng = np.random.default_rng(13)
        n = 4000
        X = rng.normal(size=(n, 2))
        off = np.log(rng.integers(5, 50, n))
        y = rng.poisson(np.exp(0.3 + 0.5 * X[:, 0] - 0.2 * X[:, 1] + off))
        r = poisson_glm(y, X, off)
        np.testing.assert_allclose(r["beta"], [0.3, 0.5, -0.2], atol=0.03)
        self.assertLess(abs(r["dispersion"] - 1.0), 0.1)
        self.assertGreater(r["deviance_explained"], 0.3)

    def test_external_check_runs(self):
        import pandas as pd
        from trace_ls.priority import external_check
        rng = np.random.default_rng(16)
        n = 20
        d = pd.DataFrame({"consensus": rng.random(n), "H_top": rng.random(n), "H_mean": rng.random(n),
                          "E_top": rng.integers(1000, 10**6, n), "pop_total": rng.integers(10**5, 10**7, n),
                          "area_km2": rng.uniform(50, 3000, n), "mean_slope": rng.uniform(1, 25, n),
                          "exposure_units": rng.integers(20, 400, n)})
        d["recorded_events"] = rng.poisson(d.exposure_units * np.exp(0.5 * d.consensus) / 10)
        res = external_check(d, rng, 200)
        self.assertEqual(res["n_units"], n)
        self.assertIn("priority_only", res["poisson_counts"])
        self.assertIn("H_top", res["hazard_partial_log_density_given_log_pop_density"])
        self.assertEqual(len(res["poisson_counts"]["hazard_exposure"]["beta"]), 3)
        self.assertIn("mean_slope", res["baselines_spearman"])

    def test_assign_folds_partition(self):
        rng = np.random.default_rng(14)
        x, y = rng.uniform(0, 1e5, 5000), rng.uniform(0, 1e5, 5000)
        ev = rng.choice(5000, 400, replace=False)
        fold, block = assign_folds(x, y, ev, 25000, 5, np.random.default_rng(0))
        self.assertEqual(set(np.unique(fold)), set(range(5)))
        for b in np.unique(block):                       # a block never straddles folds
            self.assertEqual(np.unique(fold[block == b]).size, 1)
        counts = np.bincount(fold[ev], minlength=5)
        self.assertLessEqual(counts.max() - counts.min(), np.bincount(block[ev]).max())

    def test_two_stage_outputs(self):
        rng = np.random.default_rng(15)
        n_cells, n_ev = 2000, 150
        x, y = rng.uniform(0, 1e5, n_ev), rng.uniform(0, 1e5, n_ev)
        rows = rng.choice(n_cells, n_ev, replace=False)
        good = rng.random(n_cells)
        good[rows] = 0.8 + 0.2 * good[rows]                # model A ranks events high
        vals = {"A": good, "B": rng.random(n_cells)}
        mc = np.vstack([rows, rng.choice(n_cells, n_ev)])  # realisation 0 = reported cells
        vals_ev = {k: v for k, v in vals.items()}
        models, pairs = two_stage(vals_ev, _block_ids(x, y, 25000), rng, 300, [("A", "B")], ["A", "B"],
                                  mc_rows=mc)
        self.assertEqual(list(models.model), ["A", "B"])
        self.assertTrue((models.auc_2s_lo <= models.auc_2s_mean).all())
        self.assertTrue((models.auc_2s_mean <= models.auc_2s_hi).all())
        self.assertAlmostEqual(float(models.p_best_2s.sum()), 1.0)
        self.assertEqual(len(pairs), 1)
        self.assertGreater(pairs.delta_mean.iloc[0], 0)


class TestProofsAndProv(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        (d / "in.csv").write_text("a,b\n1,2\n")
        (d / "out.csv").write_text("u,s\n1,0.5\n")
        self.recs = [{"unit": i, "score": round(i / 7, 6)} for i in range(9)]
        self.tree = MerkleTree.from_records(self.recs)
        self.led = Ledger(d / "ledger.jsonl", d)
        self.led.genesis({"test": True})
        self.led.append("prep", params={"k": 1}, inputs=[self.led.artefact(d / "in.csv")])
        self.led.append("priority", params={"k": 2}, inputs=[self.led.artefact(d / "in.csv")],
                        outputs=[self.led.artefact(d / "out.csv")], merkle_roots={"units": self.tree.root})
        self.led.append("other", merkle_roots={"units": "0" * 64})
        self.d = d

    def tearDown(self):
        self.tmp.cleanup()

    def _doc(self, i=4):
        return {"unit": i, "record": self.recs[i], "proof": self.tree.proof(i), "root": self.tree.root,
                "ledger_step": "priority", "root_key": "units"}

    def test_proof_chain_and_head(self):
        lp = self.d / "ledger.jsonl"
        r = verify_unit_proof(self._doc(), lp, expected_head=self.led.head)
        self.assertTrue(r["ok"], r)
        self.assertFalse(verify_unit_proof(self._doc(), lp, expected_head="f" * 64)["ok"])
        doc = self._doc()
        doc["ledger_step"] = "other"                     # root must sit in the named step's block
        self.assertFalse(verify_unit_proof(doc, lp)["root_in_ledger_block"])
        lines = lp.read_text().splitlines()
        b = json.loads(lines[1])
        b["params"]["k"] = 5
        lines[1] = json.dumps(b)
        lp.write_text("\n".join(lines) + "\n")
        self.assertFalse(verify_unit_proof(self._doc(), lp)["chain_ok"])

    def test_prov_export(self):
        doc = export_prov(self.d / "ledger.jsonl")
        self.assertEqual(check_prov_json(doc), [])
        self.assertEqual(len(doc["activity"]), 4)
        self.assertEqual(len(doc["wasInformedBy"]), 3)
        self.assertEqual(len(doc["entity"]), 2)           # in.csv used twice -> one entity
        self.assertEqual(len(doc["used"]), 2)
        act = next(a for a in doc["activity"].values() if a["tls:step"] == "priority")
        self.assertEqual(act["tls:merkle_root_units"], self.tree.root)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_javascript_verifier(self):
        proof = self.d / "proof.json"
        script = ("const v=require(process.argv[1]);const fs=require('fs');"
                  "v.verifyAll(JSON.parse(fs.readFileSync(process.argv[2],'utf8')),"
                  "fs.readFileSync(process.argv[3],'utf8'),process.argv[4])"
                  ".then(r=>process.stdout.write(JSON.stringify(r)));")

        def js(doc, head):
            proof.write_text(json.dumps(doc))
            out = subprocess.run(["node", "-e", script, str(ROOT / "verifier" / "verify-core.js"),
                                  str(proof), str(self.d / "ledger.jsonl"), head],
                                 capture_output=True, text=True, check=True).stdout
            return json.loads(out)

        r = js(self._doc(), self.led.head)
        self.assertTrue(r["ok"] and r["chain_ok"] and r["anchor_ok"] and r["root_in_ledger_block"], r)
        bad = self._doc()
        bad["record"] = dict(bad["record"], score=0.123)
        self.assertFalse(js(bad, self.led.head)["ok"])
        self.assertFalse(js(self._doc(), "a" * 64)["ok"])


if __name__ == "__main__":
    unittest.main()


class TestPositionalTraining(unittest.TestCase):
    def setUp(self):
        import numpy as np
        rng = np.random.default_rng(3)
        self.X = rng.normal(size=(600, 4))
        self.pos = np.arange(60)
        self.X[self.pos] += 0.8
        self.bg = np.arange(60, 600)

    def test_weighted_logit_reproduces_logit_model(self):
        import numpy as np
        from trace_ls.models import LogitModel
        from trace_ls.positional import WeightedLogit, _balanced
        X = np.vstack([self.X[self.pos], self.X[self.bg]])
        y = np.r_[np.ones(60), np.zeros(540)]
        ap, ab = _balanced(60, 540)
        a = LogitModel(C=1.0).fit(X, y)
        b = WeightedLogit(1.0).fit(X, y, np.r_[np.full(60, ap), np.full(540, ab)], scale_w=np.ones(600))
        self.assertLess(np.max(np.abs(a.std_coef - b.std_coef)), 1e-3)

    def test_em_with_single_candidates_equals_lr(self):
        import numpy as np
        from trace_ls.positional import WeightedLogit, _balanced, fit_em
        ptr = np.arange(61)
        m_em, info = fit_em(self.X, ptr, self.pos.copy(), self.bg, 1.0)
        X = np.vstack([self.X[self.pos], self.X[self.bg]])
        ap, ab = _balanced(60, 540)
        m = WeightedLogit(1.0).fit(X, np.r_[np.ones(60), np.zeros(540)],
                                   np.r_[np.full(60, ap), np.full(540, ab)], scale_w=np.ones(600))
        self.assertLess(np.max(np.abs(m_em.std_coef - m.std_coef)), 1e-8)
        self.assertTrue(info["converged"])

    def test_em_weights_favour_likely_cells_and_relocations_stay_in_disks(self):
        import numpy as np
        from trace_ls.positional import fit_em, relocate
        rng = np.random.default_rng(0)
        # each event: its true cell plus three decoys drawn from the background
        idx, ptr = [], [0]
        for i in self.pos:
            c = np.r_[i, rng.choice(self.bg, 3, replace=False)]
            idx.append(np.sort(c)); ptr.append(ptr[-1] + 4)
        idx, ptr = np.concatenate(idx), np.asarray(ptr)
        m, info = fit_em(self.X, ptr, idx, self.bg, 1.0)
        eta = m.decision(self.X[idx])
        hit = 0
        for e, i in enumerate(self.pos):
            seg = idx[ptr[e]:ptr[e + 1]]
            hit += int(seg[np.argmax(eta[ptr[e]:ptr[e + 1]])] == i)
        self.assertGreater(hit, 30)          # well above the 15 expected by chance
        r = relocate(ptr, idx, rng, 10)
        for e in range(60):
            self.assertTrue(set(r[:, e]).issubset(set(idx[ptr[e]:ptr[e + 1]])))



class TestFoldConsistencyAndEffort(unittest.TestCase):
    def test_fold_ranker_matches_within_fold_percentiles(self):
        from trace_ls.validation import FoldRanker, within_fold_percentiles
        rng = np.random.default_rng(3)
        n, k = 400, 4
        cell_fold = rng.integers(0, k, n)
        base = rng.normal(size=n)
        fold_scores = [base + 0.1 * f for f in range(k)]
        ref = within_fold_percentiles(fold_scores[0], cell_fold)   # fold 0 cells under model 0
        rk = FoldRanker(fold_scores, cell_fold)
        cells0 = np.flatnonzero(cell_fold == 0)
        ev_fold = np.zeros(cells0.size, int)
        got = rk.pct(ev_fold, *rk.index(ev_fold, cells0[None, :]))[0]
        np.testing.assert_allclose(got, ref[cells0], atol=1e-12)
        # a cell of another fold is ranked against fold 0 with model 0
        other = np.flatnonzero(cell_fold == 1)[:3]
        val = rk.pct(np.zeros(3, int), *rk.index(np.zeros(3, int), other[None, :]))[0]
        s0 = np.sort(fold_scores[0][cells0])
        exp = (np.searchsorted(s0, fold_scores[0][other], "left") +
               0.5 * (np.searchsorted(s0, fold_scores[0][other], "right") -
                      np.searchsorted(s0, fold_scores[0][other], "left"))) / cells0.size
        np.testing.assert_allclose(val, exp)

    def test_boyce_index(self):
        from trace_ls.validation import boyce_index
        rng = np.random.default_rng(1)
        self.assertGreater(boyce_index(np.sqrt(rng.random(5000))), 0.9)     # presences favour high values
        self.assertLess(abs(boyce_index(rng.random(5000))), 0.5)

    def test_profile_share_recovers_known_share(self):
        from trace_ls.effort import UnitAggregator, calibrate_share, profile_share
        rng = np.random.default_rng(7)
        n = 3000
        z = rng.normal(size=(n, 2))
        lp = np.log1p(rng.lognormal(5, 1, n))
        beta, gamma, s_true = np.array([0.8, -0.4]), 1.2, 0.6
        codes = rng.integers(0, 25, n)
        agg = UnitAggregator(codes, np.arange(25))
        lam = np.exp(z @ beta + (1 - s_true) * gamma * lp)
        D = agg.sum(lam) * 1000
        r = profile_share(z @ beta, lp, gamma, agg, D, np.round(np.arange(-1, 2.001, 0.01), 3))
        self.assertAlmostEqual(r["s_hat"], s_true, places=2)
        curve = pd.DataFrame({"s_true": [0.0, 0.5, 1.0], "s_hat_mean": [0.1, 0.8, 1.6]})
        self.assertAlmostEqual(calibrate_share(0.8, curve), 0.5)
        self.assertAlmostEqual(calibrate_share(0.45, curve), 0.25)
