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

# Stats of weight_base_top_ptUp_rel / SF(genTop_pt) over the central tree of the input file,
# booked in its event loop and read by the shifted trees (see DefineTopPtFactor).
top_pt_norm_stats = None
# The normalisation is printed once per input file, not once per shifted tree.
top_pt_norm_printed = False
# Largest relative spread of that ratio accepted as one constant (float rounding is ~1e-7).
top_pt_norm_tolerance = 1e-5


def DefineTopPtFactor(df, global_params, top_pt_col, *, is_central_tree):
    """Define top_pt_factor, the top pT SF of the nominal weight, on every row.

    The anaTuple stores the SF as top_pt_col = SF(genTop_pt) * K, where
    K = sum(genWeight) / sum(genWeight * SF) over all generated events of the dataset (the
    anaCache denominator of the top_pt variation), so the reweighting keeps the cross
    section. Shifted trees read this column from the central tree through the Central
    friend. For an event that only the shift selects, the central row is a placeholder and
    the column is 0 there (cms-flaf/HH_bbWW#270). Such rows get SF(genTop_pt) * K instead,
    with the SF from the top_pt producer of Corrections (configured as in
    corrections.top_pt) and K measured on the central tree of the same file, over its rows
    with a stored value (the AnalysisCache stage also sees the placeholder rows there, which
    hold 0). K is one constant per dataset, which is checked.

    The central tree uses the stored column as it is and books the measurement of K. The
    shifted trees are defined after the central snapshot has run, so K is known by then.
    """
    global top_pt_norm_stats, top_pt_norm_printed
    import math

    from Corrections.top_pt import TopPtCorrProducer

    cfg = global_params.get("corrections", {}).get("top_pt")
    if cfg is None:
        raise RuntimeError(
            f"{top_pt_col} is present, but corrections.top_pt is not configured."
        )
    producer = TopPtCorrProducer(
        era=global_params["era"],
        branch=cfg.get("branch", "TTInfo_top_pt"),
        parameterization=cfg.get("parameterization", "data_nlo"),
        max_pt=cfg.get("max_pt", None),
    )
    if not df.HasColumn(producer.branch):
        raise RuntimeError(
            f"{top_pt_col} is present, but the top pT branch '{producer.branch}' is not."
        )
    # The producer's own expressions, defined here rather than through getWeight: getWeight
    # looks the top pT branch up in GetColumnNames(), which lists a column of the Central
    # friend only with its "Central." prefix, so in a shifted tree it would see no top pT
    # branch and leave the reweighting at 1. The helper columns get names of their own, so
    # that a same-named column of the Central friend can never stand in for them.
    producer.pt_branch = "top_pt_factor_pt"
    producer.sf_branch = "top_pt_factor_sfs"
    sf = "top_pt_factor_sf"
    df = df.Define(producer.pt_branch, producer._pt_expr())
    df = df.Define(producer.sf_branch, producer._sf_expr())
    df = df.Define(sf, f"static_cast<float>({producer._reweight_expr()})")
    if is_central_tree:
        top_pt_norm_stats = (
            # Only rows with a stored value: placeholder rows (stored 0, #270) are in the
            # central event loop of the AnalysisCache stage, which reads the central tree
            # without the valid filter of the histTuple stage.
            df.Filter(
                f"{sf} > 0 && {top_pt_col} > 0 && std::isfinite({top_pt_col})",
                "top pT SF > 0 and stored top pT weight, for the top pT normalisation",
            )
            .Define("top_pt_norm_ratio", f"static_cast<double>({top_pt_col}) / {sf}")
            .Stats("top_pt_norm_ratio")
        )
        top_pt_norm_printed = False
        return df.Define("top_pt_factor", f"static_cast<float>({top_pt_col})")
    if top_pt_norm_stats is None:
        raise RuntimeError(
            "The top pT normalisation is measured on the central tree, which must be"
            " processed before the shifted trees."
        )
    stats = top_pt_norm_stats.GetValue()
    if stats.GetN() == 0:
        # No central row passed the selection, so K is unknown. That is an error only if a
        # row of this tree needs it.
        print(
            "WARNING: no central row with a top pT SF: the top pT normalisation is unknown."
        )
        return df.Define(
            "top_pt_factor",
            f"{top_pt_col} != 0 ? static_cast<float>({top_pt_col})"
            ' : throw std::runtime_error("top pT normalisation unknown: no central row'
            ' with a top pT SF passed the selection")',
        )
    norm = stats.GetMean()
    spread = (stats.GetMax() - stats.GetMin()) / norm if norm > 0 else math.nan
    # written so that a NaN fails it
    if not (norm > 0 and math.isfinite(norm) and spread <= top_pt_norm_tolerance):
        raise RuntimeError(
            f"{top_pt_col} / SF({producer.branch}) is not one constant in the central tree"
            f" (min {stats.GetMin()}, max {stats.GetMax()}). Is the file a single dataset,"
            " and is corrections.top_pt the configuration the anaTuples were made with?"
        )
    if not top_pt_norm_printed:
        print(
            f"Top pT normalisation from the central tree: {norm:.9f}"
            f" (spread {spread:.1e})"
        )
        top_pt_norm_printed = True
    return df.Define(
        "top_pt_factor",
        f"{top_pt_col} != 0 ? static_cast<float>({top_pt_col})"
        f" : static_cast<float>({sf} * {norm!r})",
    )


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
    # the SF once (top_pt_factor, see DefineTopPtFactor). Up and Down both remove it
    # (uncorrected weight): a one-sided uncertainty.
    weight_base_name = global_params.get("weight_base_branch", "weight_base")
    top_pt_col = f"{weight_base_name}_top_ptUp_rel"
    if process_group != "data" and dfw.df.HasColumn(top_pt_col):
        weights_this_process.add("top_pt")
        if not dfw.df.HasColumn("top_pt_factor"):
            dfw.df = DefineTopPtFactor(
                dfw.df, global_params, top_pt_col, is_central_tree=df_is_central
            )
            dfw.df = dfw.df.Define(
                "top_pt_unc_Up",
                "top_pt_factor != 0 ? float(1.0 / top_pt_factor) : 0.f",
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
