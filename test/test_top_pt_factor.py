#!/usr/bin/env python3
"""The top pT factor of the nominal weight is finite and non-zero on every row of a shifted tree.

A shifted histTuple tree reads weight_base_top_ptUp_rel from the central anaTuple tree through
the Central friend. For an event that only the shift selects, the central row is a placeholder
(valid == false) and the column is 0 there (cms-flaf/HH_bbWW#270). DefineTopPtFactor fills such
rows with SF(genTop_pt) * K, K measured on the central tree. The trees here are a small fused
file: four events, the last a placeholder in the central tree that the shift selects.

Needs ROOT: run inside the analysis environment (source env.sh).
"""

import math
import os
import sys
import tempfile
import unittest

import pytest
import yaml

pytestmark = pytest.mark.needs_root

ana_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ana_path not in sys.path:
    sys.path.insert(0, ana_path)
os.environ.setdefault("ANALYSIS_PATH", ana_path)

import ROOT  # noqa: E402

from Analysis import histTupleDef  # noqa: E402

TOP_PT_COL = "weight_base_top_ptUp_rel"
# per event: the two top pTs, central valid, shifted valid
EVENTS = [
    ((80.0, 120.0), True, True),
    ((250.0, 40.0), True, True),
    ((300.0, 500.0), True, False),
    ((150.0, 210.0), False, True),  # selected by the shift only
]
NORM = 0.98


def top_pt_sf(pts):
    """data_nlo per-top SF, geometric mean over the tops (Corrections top_pt.py)."""
    sfs = [math.exp(0.0615 - 0.0005 * pt) for pt in pts]
    return math.prod(sfs) ** (1.0 / len(sfs))


def write_tree(file_name, tree_name, rows, mode, with_top_pt_col, extra=()):
    """rows: (genTop_pt, valid, weight_base_top_ptUp_rel) per event; extra: (name, expr)."""
    df = ROOT.RDataFrame(len(rows))
    pts = "{" + ",".join("{%sf, %sf}" % pt for pt, _, _ in rows) + "}"
    valid = "{" + ",".join("true" if v else "false" for _, v, _ in rows) + "}"
    rel = (
        "{"
        + ",".join('std::nanf("")' if math.isnan(r) else f"{r!r}f" for _, _, r in rows)
        + "}"
    )
    df = (
        df.Define(
            "genTop_pt",
            f"static const std::vector<ROOT::RVecF> v{pts}; return v[rdfentry_];",
        )
        .Define(
            "valid", f"static const std::vector<bool> v{valid}; return v[rdfentry_];"
        )
        .Define(
            TOP_PT_COL, f"static const std::vector<float> v{rel}; return v[rdfentry_];"
        )
        .Define("weight_base", "1.f")
    )
    for name, expr in extra:
        df = df.Define(name, expr)
    opts = ROOT.RDF.RSnapshotOptions()
    opts.fMode = mode
    columns = (
        ["genTop_pt", "valid", "weight_base"]
        + ([TOP_PT_COL] if with_top_pt_col else [])
        + [name for name, _ in extra]
    )
    df.Snapshot(tree_name, file_name, columns, opts)


class TopPtFactorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ana_path, "config", "global.yaml")) as f:
            cls.global_params = yaml.safe_load(f)
        cls.global_params["era"] = "Run3_2022EE"

    def setUp(self):
        histTupleDef.top_pt_norm_stats = None
        self.tmp = tempfile.TemporaryDirectory()
        self.file_name = os.path.join(self.tmp.name, "anaTuple.root")
        self.files = []

    def tearDown(self):
        for f in self.files:
            f.Close()
        self.tmp.cleanup()

    def make_file(self, norms, central_extra=()):
        # the central tree: the SF times K on valid rows, 0 on the placeholder row
        central = [
            (pt, c, top_pt_sf(pt) * norm if c else 0.0)
            for (pt, c, _), norm in zip(EVENTS, norms)
        ]
        # the shifted tree stores no top pT weight: it is read from the central friend
        shifted = [(pt, s, 0.0) for pt, _, s in EVENTS]
        write_tree(self.file_name, "Events", central, "RECREATE", True, central_extra)
        write_tree(self.file_name, "Events__JES_Total__Up", shifted, "UPDATE", False)

    def central_df(self, selection="true", valid_only=True):
        f = ROOT.TFile.Open(self.file_name)
        self.files.append(f)
        df = ROOT.RDataFrame(f.Get("Events")).Filter(selection)
        if valid_only:
            df = df.Filter("valid")
        return histTupleDef.DefineTopPtFactor(
            df, self.global_params, TOP_PT_COL, is_central_tree=True
        )

    def shifted_df(self):
        f = ROOT.TFile.Open(self.file_name)
        self.files.append(f)
        tree = f.Get("Events__JES_Total__Up")
        # the shifted tree reads the central columns through the Central friend, as in FLAF
        tree.AddFriend(f.Get("Events"), "Central")
        df = ROOT.RDataFrame(tree).Filter("valid")
        return histTupleDef.DefineTopPtFactor(
            df, self.global_params, TOP_PT_COL, is_central_tree=False
        )

    def test_central_tree_unchanged(self):
        self.make_file([NORM] * len(EVENTS))
        df = self.central_df()
        factors = list(df.Take["float"]("top_pt_factor").GetValue())
        stored = list(df.Take["float"](TOP_PT_COL).GetValue())
        self.assertEqual(factors, stored)

    def test_shift_only_event_gets_its_weight(self):
        self.make_file([NORM] * len(EVENTS))
        self.central_df().Count().GetValue()  # the central snapshot's event loop
        df = self.shifted_df()
        factors = list(df.Take["float"]("top_pt_factor").GetValue())
        stored = list(df.Take["float"](TOP_PT_COL).GetValue())
        shift_selected = [e for e in EVENTS if e[2]]
        self.assertEqual(len(factors), len(shift_selected))
        for (pt, central_valid, _), factor, rel in zip(shift_selected, factors, stored):
            self.assertTrue(math.isfinite(factor) and factor > 0)
            if central_valid:
                self.assertEqual(factor, rel)
            else:
                self.assertEqual(rel, 0.0)
                self.assertAlmostEqual(factor, top_pt_sf(pt) * NORM, places=6)

    def test_placeholder_rows_in_the_central_tree(self):
        # The AnalysisCache stage reads the central tree without the valid filter, so its
        # placeholder rows (stored column 0) are in the event loop. They must not enter K.
        self.make_file([NORM] * len(EVENTS))
        central = self.central_df(valid_only=False)
        factors = list(central.Take["float"]("top_pt_factor").GetValue())
        stored = list(central.Take["float"](TOP_PT_COL).GetValue())
        self.assertEqual(factors, stored)  # the central tree keeps the stored column
        df = self.shifted_df()
        factors = list(df.Take["float"]("top_pt_factor").GetValue())
        shift_selected = [e for e in EVENTS if e[2]]
        for (pt, central_valid, _), factor in zip(shift_selected, factors):
            if not central_valid:
                self.assertAlmostEqual(factor, top_pt_sf(pt) * NORM, places=6)

    def check_shift_only_rows(self):
        df = self.shifted_df()
        factors = list(df.Take["float"]("top_pt_factor").GetValue())
        shift_selected = [e for e in EVENTS if e[2]]
        for (pt, central_valid, _), factor in zip(shift_selected, factors):
            if not central_valid:
                self.assertAlmostEqual(factor, top_pt_sf(pt) * NORM, places=6)

    def test_non_finite_and_negative_values_do_not_enter_the_normalisation(self):
        self.make_file([NORM, math.nan, -0.5, NORM])
        self.central_df().Count().GetValue()
        self.check_shift_only_rows()

    def test_only_negative_values_leave_the_normalisation_unknown(self):
        self.make_file([-NORM] * len(EVENTS))
        self.central_df().Count().GetValue()
        df = self.shifted_df()
        with self.assertRaises(Exception):
            df.Take["float"]("top_pt_factor").GetValue()

    def test_central_column_does_not_shadow_the_sf(self):
        # a top pT SF column stored in the central tree, 0 on the placeholder row, must not
        # stand in for the SF the shifted tree computes from genTop_pt
        self.make_file([NORM] * len(EVENTS), central_extra=[("top_pt_reweight", "0.f")])
        self.central_df().Count().GetValue()
        self.check_shift_only_rows()

    def test_normalisation_must_be_one_constant(self):
        self.make_file([NORM, NORM, 0.9, NORM])
        self.central_df().Count().GetValue()
        with self.assertRaisesRegex(RuntimeError, "not one constant"):
            self.shifted_df()

    def test_unknown_normalisation_fails_where_needed(self):
        self.make_file([NORM] * len(EVENTS))
        self.central_df(selection="false").Count().GetValue()
        df = self.shifted_df()
        # the shift-only event needs the normalisation, which no central row measured
        with self.assertRaises(Exception):
            df.Take["float"]("top_pt_factor").GetValue()

    def test_shifted_tree_needs_the_central_tree_first(self):
        self.make_file([NORM] * len(EVENTS))
        with self.assertRaisesRegex(RuntimeError, "central tree"):
            self.shifted_df()


if __name__ == "__main__":
    unittest.main()
