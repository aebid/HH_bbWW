import importlib
from FLAF.Common.Utilities import *
from FLAF.Common.HistHelper import *
from Corrections.CorrectionsCore import getSystName, central
from FLAF.Common.Setup import Setup

if __name__ == "__main__":
    sys.path.append(os.environ["ANALYSIS_PATH"])

initialized = False
analysis = None


def Initialize():
    global initialized
    if not initialized:
        ROOT.gROOT.ProcessLine(f".include {os.environ['ANALYSIS_PATH']}")
        ROOT.gInterpreter.Declare(f'#include "FLAF/include/HistHelper.h"')
        ROOT.gInterpreter.Declare(f'#include "FLAF/include/Utilities.h"')
        ROOT.gROOT.ProcessLine(f'#include "FLAF/include/MT2.h"')
        ROOT.gROOT.ProcessLine(f'#include "FLAF/include/Lester_mt2_bisect.cpp"')
        ROOT.gROOT.ProcessLine('#include "FLAF/include/AnalysisTools.h"')
        ROOT.gROOT.ProcessLine('#include "FLAF/include/AnalysisMath.h"')
        for header in [
            "Helpers.h",
            "NeutrinoReco.h",
            "TopCandidates.h",
            "HHKinematics.h",
        ]:
            DeclareHeader(os.path.join(os.environ["ANALYSIS_PATH"], "include", header))
        initialized = True


def analysis_setup(setup):
    global analysis
    analysis_import = setup.global_params["analysis_import"]
    analysis = importlib.import_module(f"{analysis_import}")


def GetDfw(df, setup, dataset_name, *, corrections, stage=None):
    global_params = setup.global_params
    isData = dataset_name == "data"
    era = global_params["era"]
    dfw = analysis.DataFrameBuilderForHistograms(df, global_params, era)
    new_dfw = analysis.PrepareDfForHistograms(dfw, isData, stage)
    return new_dfw


central_df_weights_computed = False


def DefineWeightForHistograms(
    *,
    dfw,
    isData,
    uncName,
    uncScale,
    unc_cfg_dict,
    hist_cfg_dict,
    global_params,
    final_weight_name,
    df_is_central,
    corrections,
):
    global central_df_weights_computed
    is_central = uncName == central
    if not isData and (not central_df_weights_computed or not df_is_central):
        lepton_legs = ["lep1", "lep2"]
        offline_legs = ["lep1", "lep2"]
        triggers_to_use = set()
        channels = global_params["channelSelection"]
        for channel in channels:
            trigger_list = global_params.get("triggers", {}).get(channel, [])
            for trigger in trigger_list:
                if trigger not in corrections.trigger_dict.keys():
                    raise RuntimeError(
                        f"Trigger does not exist in triggers.yaml, {trigger}"
                    )
                triggers_to_use.add(trigger)

        dfw.df, all_weights = corrections.getNormalisationCorrections(
            dfw.df,
            lepton_legs=lepton_legs,
            offline_legs=offline_legs,
            trigger_names=triggers_to_use,
            unc_source=uncName,
            unc_scale=uncScale,
            ana_caches=None,
            return_variations=is_central and global_params["compute_unc_histograms"],
            use_genWeight_sign_only=True,
        )
        if df_is_central:
            central_df_weights_computed = True

    categories = global_params["categories"]
    boosted_categories = global_params.get("boosted_categories", [])
    process_group = global_params["process_group"]
    weights_this_process = set(corrections.to_apply.keys())
    # Mode "none" still loads btag (WP-id branches) but does not create SF
    # columns. GetWeight must not multiply by weight_bTagShape_Central then.
    btag_mode = (
        corrections.to_apply.get("btag", {}).get("modes", {}).get("HistTuple", "none")
    )
    if btag_mode not in ("shape", "shape_and_norm", "wp"):
        weights_this_process.discard("btag")
    # the electron reconstruction SF branches exist only where ele.reco_sf is set
    if corrections.to_apply.get("ele", {}).get("reco_sf", False):
        weights_this_process.add("eleReco")
    # The light-flavour AK8 tag SF (HH_bbWW#264) applies to light jets of every MC process,
    # also where the Hbb SF below does not.
    if "fatjet" in weights_this_process and corrections.to_apply["fatjet"].get(
        "light_mistag", False
    ):
        weights_this_process.add("fatjet_light")
    # The AK8 Hbb SF applies to real resonant X->bb jets only (signals and the processes in
    # fatjet_resonant_processes). Other processes get SF = 1 and the flat fatjet_nonres nuisance.
    if "fatjet" in weights_this_process and not (
        process_group == "signals"
        or global_params.get("process_name")
        in global_params.get("fatjet_resonant_processes", [])
    ):
        weights_this_process.discard("fatjet")
        weights_this_process.add("fatjet_nonres")
        nonres_unc = float(global_params.get("fatjet_nonres_unc", 0.0))
        for scale, sign in (("Up", 1.0), ("Down", -1.0)):
            col = f"fatjet_nonres_{scale}"
            if not dfw.df.HasColumn(col):
                dfw.df = dfw.df.Define(col, f"{1.0 + sign * nonres_unc}f")
    # Top pT reweighting. Corrections stores the SF only as the Up/Down _rel columns, with a
    # central of 1, and only in the samples of the top_pt correction (TT). The nominal applies
    # the SF once. Up and Down both remove it (uncorrected weight): a one-sided uncertainty.
    # HasColumn also finds the column in shifted trees, where it comes from the central friend.
    top_pt_col = "weight_base_top_ptUp_rel"
    if process_group != "data" and dfw.df.HasColumn(top_pt_col):
        weights_this_process.add("top_pt")
        if not dfw.df.HasColumn("top_pt_unc_Up"):
            dfw.df = dfw.df.Define(
                "top_pt_unc_Up",
                f"{top_pt_col} != 0 ? float(1.0 / {top_pt_col}) : 0.f",
            )
            dfw.df = dfw.df.Define("top_pt_unc_Down", "top_pt_unc_Up")

    total_weight_expression = (
        analysis.GetWeight(
            weights_this_process,
            weight_base_name=global_params.get("weight_base_branch", "weight_base"),
        )
        if process_group != "data"
        else "1"
    )  # are we sure?
    weight_name = "final_weight"
    if weight_name not in dfw.df.GetColumnNames():
        dfw.df = dfw.df.Define(weight_name, total_weight_expression)
    if not is_central:
        norm_cfg = unc_cfg_dict["norm"].get(uncName, {})
        # An entry may name the correction its expression is built from.
        # HistTupleProducer asks for every norm uncertainty on every sample, but a
        # correction carrying a `processes:` list -- dy_hhbbtautau is the only one --
        # defines its branches for those processes alone, so the expression fails to
        # compile everywhere else ("use of undeclared identifier"). Where the correction
        # does not apply, the variation is the central weight: a nuisance with no effect
        # on that process, rather than an error.
        requires = norm_cfg.get("requires")
        if "expression" in norm_cfg and (
            requires is None or requires in weights_this_process
        ):
            weight_name = norm_cfg["expression"].format(scale=uncScale)
    dfw.df = dfw.df.Define(final_weight_name, weight_name)
