#!/usr/bin/env python3
"""The preprocess step's member_variations and low-mass paths on synthetic histograms.

The DL card's model (config/Datacards/DL/dl_spin0.yaml), with made-up one-era histograms:
- alphas_shape: each listed member at its own 101 / 102 histogram, the unlisted ones (VVV) at
  their nominal, summed per card background; a member missing either histogram, or with
  non-finite ones, stops the step; nominal_only (the pooled DY fit) builds none of them;
- the low-mass DY estimate without a nuisance: only the member uncertainties scale it.

    python3 test/test_preprocess_runtime.py    (needs ROOT and uproot, e.g. in the CMSSW
                                                environment; under pytest without them it is skipped)
"""

import os
import sys
import unittest

import numpy as np

try:
    import ROOT  # noqa: F401
    import uproot  # noqa: F401
except ImportError:
    # FLAF's CI image has no ROOT; the test runs where the preprocessing does (CMSSW)
    import pytest

    pytest.skip("needs ROOT and uproot (CMSSW environment)", allow_module_level=True)

ANALYSIS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ANALYSIS, "Analysis"))

from EqualSignalBinning import Binning, Card  # noqa: E402

CARD = os.path.join(ANALYSIS, "config", "Datacards", "DL", "dl_spin0.yaml")
N = 4


def hist(*values):
    v = np.array(values, dtype=float)
    return v, 0.1 * v


class MemberVariations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binning = Binning(Card(CARD, "Run3_22_23"), "Run3_22_23", {}, None, None)

    def raw(self):
        """TT + ttV (TT), VV + VVV (Minor); VVV has no alpha_s members (not listed)."""
        r = {}
        for i, m in enumerate(("TT", "ttV", "VV", "VVV")):
            r[m] = hist(*([10.0 * (i + 1)] * N))
            if m != "VVV":
                r[f"{m}_pdf_shape_{m}_101"] = hist(*([10.0 * (i + 1) - 1] * N))
                r[f"{m}_pdf_shape_{m}_102"] = hist(*([10.0 * (i + 1) + 2] * N))
        return r

    def test_listed_and_unlisted_members(self):
        out = self.binning.build_processes(self.raw(), "SR_recovery", False, 300)
        tt, minor = out["TT"], out["Minor"]
        # TT = TT (10) + ttV (20): Down = 9 + 19, Up = 12 + 22
        np.testing.assert_allclose(tt["_alphas_shape_Down"][0], 28.0)
        np.testing.assert_allclose(tt["_alphas_shape_Up"][0], 34.0)
        # Minor = VV (30) + VVV (40, nominal): Down = 29 + 40, Up = 32 + 40
        np.testing.assert_allclose(minor["_alphas_shape_Down"][0], 69.0)
        np.testing.assert_allclose(minor["_alphas_shape_Up"][0], 72.0)
        # the variances are the nominal's
        np.testing.assert_allclose(tt["_alphas_shape_Up"][1], tt[""][1])

    def test_missing_histogram(self):
        raw = self.raw()
        del raw["ttV_pdf_shape_ttV_102"]
        with self.assertRaisesRegex(RuntimeError, "ttV_pdf_shape_ttV_102 is missing"):
            self.binning.build_processes(raw, "SR_recovery", False, 300)

    def test_non_finite_histogram(self):
        raw = self.raw()
        raw["VV_pdf_shape_VV_101"] = hist(*([np.nan] * N))
        with self.assertRaisesRegex(RuntimeError, "VV_pdf_shape_VV_101 is not finite"):
            self.binning.build_processes(raw, "SR_recovery", False, 300)

    def test_nominal_only(self):
        # the pooled DY fit reads the nominals alone: no variation is built or asked for
        raw = {m: v for m, v in self.raw().items() if "_pdf_shape_" not in m}
        out = self.binning.build_processes(raw, "SR_recovery", False, 300, True)
        self.assertFalse([s for s in out["TT"] if "alphas_shape" in s])


class LowMassWithoutNuisance(unittest.TestCase):
    def test_factors(self):
        binning = Binning(Card(CARD, "Run3_22_23"), "Run3_22_23", {}, None, None)
        lm = binning.lowmass
        self.assertIsNone(lm["nuisance"])
        self.assertEqual(lm["process"], "DY_M_10to50")
        factors = binning.lowmass_factors(
            ["", "_PDF_alphas_Up", "_PDF_alphas_Down", "_CMS_scale_j_2022Up"]
        )
        # PDF_alphas: DY_M_10to50 +-1 %; no nuisance of its own, so no 2x / 0x entries
        self.assertAlmostEqual(factors["_PDF_alphas_Up"], 1.01)
        self.assertAlmostEqual(factors["_PDF_alphas_Down"], 0.99)
        self.assertEqual(factors[""], 1.0)
        self.assertEqual(factors["_CMS_scale_j_2022Up"], 1.0)
        self.assertEqual(len(factors), 4)


if __name__ == "__main__":
    unittest.main()
