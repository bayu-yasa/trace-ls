"""End-to-end test on SYNTHETIC data: run, verify, tamper, re-execute."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from trace_ls.inventory import harmonise, read_source
from trace_ls.ledger import verify_ledger
from trace_ls.pipeline import run
from trace_ls.synthetic import make_synthetic
from trace_ls.tamper import run_tamper_tests

DEMO_CFG = Path(__file__).resolve().parents[1] / "src" / "trace_ls" / "demo_config.yaml"


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.cwd = os.getcwd()
        os.chdir(cls.root)
        make_synthetic("data", nx=120, ny=60, n_true=200)
        txt = DEMO_CFG.read_text().replace("{DATA}", "data").replace("{OUT}", "outputs")
        txt = txt.replace("mc_realizations: 100", "mc_realizations: 30").replace(
            "n_draws: 100", "n_draws: 20")
        Path("cfg.yaml").write_text(txt)
        cls.res = run("cfg.yaml", force=True, make_figures=False)

    @classmethod
    def tearDownClass(cls):
        os.chdir(cls.cwd)
        cls.tmp.cleanup()

    def test_inventory_lineage(self):
        audit = json.loads(Path("outputs/inventory_audit.json").read_text())
        self.assertEqual(audit["n_lineage_links"], audit["n_records_by_source"]["NASA_GLC"])
        self.assertLess(audit["lineage_separation_m"]["max"], 1.0)
        self.assertTrue(set(audit["lineage_date_offset_counts"]).issubset({"0", "1"}))

    def test_outputs_and_verify(self):
        vs = pd.read_csv("outputs/validation_summary.csv")
        # 15 core models + LR-TG, LR-B and PROM-lrb (LR-L needs lithology groups, none in the demo)
        # + the cross-validated ensembles ENS-2 and ENS-4
        self.assertEqual(len(vs), 20)
        self.assertTrue({"ENS-2", "ENS-4"}.issubset(set(vs.model)))
        self.assertTrue({"cbi_P2", "cbi_TG_P2", "auc_P2_mean_unconstrained"}.issubset(vs.columns))
        self.assertTrue({"LR-TG", "LR-B", "PROM-lrb"}.issubset(set(vs.model)))
        self.assertTrue({"auc_TG_P1", "auc_TG_P2_mean", "auc_TG_2s_lo", "p_best_TG_2s"}.issubset(vs.columns))
        self.assertTrue(((vs.auc_TG_P1 > 0) & (vs.auc_TG_P1 < 1)).all())
        self.assertTrue(((vs.auc_P1 > 0) & (vs.auc_P1 < 1)).all())
        self.assertTrue({"auc_2s_lo", "auc_2s_hi", "p_best_2s"}.issubset(vs.columns))
        for f in ("validation_pairs.csv", "validation_p2_priors.csv", "promethee_thresholds.csv",
                  "background_cells_target_group.csv", "simulation/sim_auc_summary.csv",
                  "simulation/sim_ranking_fidelity.csv", "simulation/sim_meta.json"):
            self.assertTrue(Path("outputs", f).exists(), f)
        steps = [json.loads(l)["step"] for l in Path("outputs/ledger.jsonl").read_text().splitlines()]
        self.assertIn("simulation", steps)
        rep = verify_ledger("outputs/ledger.jsonl", ".", expected_head=self.res["ledger_head"])
        self.assertTrue(rep["ok"], rep["failures"][:3])

    def test_positional_experiment(self):
        ps = pd.read_csv("outputs/positional/pos_validation_summary.csv").set_index("model")
        vs = pd.read_csv("outputs/validation_summary.csv").set_index("model")
        self.assertEqual(list(ps.index), ["LR", "LR-S", "LR-MC", "LR-EM", "LR-B", "LR-B-MC", "LR-B-EM"])
        # the evaluation replays the main validation's streams: identical values for shared models
        for m in ("LR", "LR-S", "LR-B"):
            for c in ("auc_P1", "auc_P2_mean", "auc_TG_P2_mean", "auc_2s_lo", "auc_TG_2s_hi"):
                self.assertAlmostEqual(ps.loc[m, c], vs.loc[m, c], places=9, msg=f"{m} {c}")
        for f in ("pos_validation_pairs.csv", "pos_coefficients.json", "pos_sim_summary.csv",
                  "pos_sim_coefficients_summary.csv", "pos_sim_meta.json"):
            self.assertTrue(Path("outputs/positional", f).exists(), f)
        info = json.loads(Path("outputs/positional/pos_coefficients.json").read_text())
        self.assertEqual(len(info["folds"]), 5)
        steps = [json.loads(l)["step"] for l in Path("outputs/ledger.jsonl").read_text().splitlines()]
        self.assertIn("positional", steps)

    def test_effort_misspecified_and_cv_design(self):
        a = json.loads(Path("outputs/effort/attribution_share.json").read_text())
        for k in ("s_hat_raw", "s_calibrated", "ci_profile_raw", "calibration_curve", "external_agreement",
                  "breakeven_s", "severity_contrast"):
            self.assertIn(k, a)
        sw = pd.read_csv("outputs/effort/share_sweep_auc.csv")
        self.assertIn("LR-B(s)", set(sw.model))
        self.assertAlmostEqual(sw.s.min(), 0.0)
        self.assertAlmostEqual(sw.s.max(), 1.0)
        f = pd.read_csv("outputs/misspecified/misspec_fidelity.csv")
        self.assertEqual(list(f.dgp), ["G0", "G1", "G2", "G3", "G4", "G5", "G6"])
        for c in ("rho_CONV", "rho_TG1", "rho_TGs", "regret_CONV", "s_hat_mean"):
            self.assertIn(c, f.columns)
        S = pd.read_csv("outputs/cv_design/cv_design_summary.csv")
        vs = pd.read_csv("outputs/validation_summary.csv").set_index("model")
        main = S[S.scheme == "main"].set_index("model")
        # the reference design re-uses the folds of the main validation
        for m in ("LR", "LR-B", "PROM-exp"):
            self.assertAlmostEqual(main.loc[m, "auc_P2_mean"], vs.loc[m, "auc_P2_mean"], places=9)
        steps = [json.loads(l)["step"] for l in Path("outputs/ledger.jsonl").read_text().splitlines()]
        for st in ("effort", "misspecified", "cv_design"):
            self.assertIn(st, steps)

    def test_tamper(self):
        df = run_tamper_tests("outputs", ".")
        ctrl = df[df.scenario == "Control (no change)"]
        self.assertFalse(bool(ctrl.detected.iloc[0]))
        must = df[(df.scenario != "Control (no change)") &
                  (df.scenario != "Suffix rewritten and re-chained (no anchor)")]
        self.assertTrue(must.detected.all(), df.to_string())

    def test_reexecution_bitwise(self):
        res2 = run("cfg.yaml", out_dir="outputs_rerun", force=True, make_figures=False)
        # every data output except the timing summary must be bit-identical
        for f in (sorted(Path("outputs").glob("*.csv")) + sorted(Path("outputs").glob("*.json")) +
                  sorted(Path("outputs/positional").glob("*")) + sorted(Path("outputs/effort").glob("*")) +
                  sorted(Path("outputs/misspecified").glob("*")) + sorted(Path("outputs/cv_design").glob("*"))):
            if f.name in ("run_summary.json", "ledger_head.json", "tamper_tests.csv", "verify_report.json"):
                continue
            g = Path("outputs_rerun") / f.relative_to("outputs")
            if g.exists():
                self.assertEqual(f.read_bytes(), g.read_bytes(), f.name)
        a = pd.read_csv("outputs/validation_summary.csv")
        b = pd.read_csv("outputs_rerun/validation_summary.csv")
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(Path("outputs/priority_units.csv").read_bytes(),
                         Path("outputs_rerun/priority_units.csv").read_bytes())

    def test_cell_and_unit_proofs(self):
        from trace_ls.ledger import verify_unit_proof
        from trace_ls.provenance import prove_cell
        maps = pd.read_csv("outputs/susceptibility_maps.csv", usecols=["cell_id"])
        cid = str(maps.cell_id.iloc[len(maps) // 2])
        doc = prove_cell("outputs", cid)
        r = verify_unit_proof(doc, "outputs/ledger.jsonl", expected_head=self.res["ledger_head"])
        self.assertTrue(r["ok"], r)
        key = next(k for k, v in doc["record"].items() if isinstance(v, float))
        doc["record"][key] = doc["record"][key] + 1e-6
        self.assertFalse(verify_unit_proof(doc, "outputs/ledger.jsonl")["ok"])
        unit = sorted(Path("outputs/proofs").glob("unit_*.json"))[0]
        r = verify_unit_proof(json.loads(unit.read_text()), "outputs/ledger.jsonl",
                              expected_head=self.res["ledger_head"])
        self.assertTrue(r["ok"], r)

    def test_prov_export(self):
        from trace_ls.provenance import check_prov_json, export_prov
        doc = export_prov("outputs/ledger.jsonl")
        self.assertEqual(check_prov_json(doc), [])
        n_blocks = len(Path("outputs/ledger.jsonl").read_text().splitlines())
        self.assertEqual(len(doc["activity"]), n_blocks)

    def test_sentinels(self):
        df, notes = read_source({"name": "UGLC", "path": "data/UGLC_Java_Raw.csv", "adapter": "uglc"})
        self.assertEqual(notes["accuracy_imputed"], 2)
        inj = df["injuries"]
        self.assertTrue(inj.isna().any())                 # sentinels became missing
        self.assertTrue((inj.dropna() >= 0).all())        # no sentinel survives


if __name__ == "__main__":
    unittest.main()
