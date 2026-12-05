"""Equal-signal binning of the DL fit inputs: the DNN score inside fixed HME windows.

The `preprocess:` step of a datacard configuration (StatInference's PreprocessShapesTask calls
it with --input, --output, --era and --config; the bins follow the card's signal). For every
mass point and datacard category it takes the DNN score inside the category's HME window,
merges the merged-histogram processes into the card's backgrounds, and bins the score into bins
of equal signal, from the top of the score down. A bin is only closed once every background in
it passes the gates of the binning configuration, for the nominal and for every Up/Down
variation; a background with `preprocess: {gates: false}` (the data-driven Fakes, whose parts can
be empty) is binned but takes no part in the gates.

Input:  <input>/<era>/<variable>/<variable>.root for every era of the card (the merged
        histograms), with <channel>/<input category>/<process>[_<variation>] histograms, either
        - 1D in the DNN score, already inside the window: the sub-regions of the booking plugin
          (<region>_HMESub_m<MX>/<category>, `input_categories` with ${MX}); or
        - 2D, DNN score on x and HME mass on y, when the binning configuration names the
          `windows` to cut out of them.
Output: the same layout under <output>, 1D in the DNN score, one file per era of the card, and
        <output>/binning.json with the bins of every window.

Member uncertainties of the card (StatInference/dc_make/member_reduction.py: QCD-scale points,
PDF members) are carried to the output in the final bins, per member, for the datacard maker to
reduce; they do not take part in the gates, which hold for the nominal and the Up/Down
variations.

Two configurations, with no overlap (Analysis/preprocess_config.py reads and checks both):
- the card: what is merged and dropped, the DY template and low-mass DY settings (the
  `preprocess:` blocks of its background processes), and every uncertainty the step builds,
  with its name, scope and value (the `preprocess:` blocks of its shape uncertainties: member
  values, control-region tilts, the DY templates' bands, the low-mass DY factors). They are
  all rebuilt in the bins of every run, whatever the binning.
- the binning: the target number of bins per window, the gates, the control-region bins and,
  for 2D inputs, the windows (--binning-config, config/Datacards/DL/binning_eqsig_DL_v2610.yaml);
  or saved edges (--edges, a binning.json this step wrote), applied as they are.
"""

import argparse
import json
import multiprocessing
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from string import Template

import numpy as np
import uproot
import yaml
import ROOT

from DYTemplate import fit_template, lowmass_boost_shape, tail_template
from preprocess_config import (
    PreprocessModel,
    matches,
    check_binning_config,
    read_saved_edges,
)

ROOT.gROOT.SetBatch(True)
# config/... paths are relative to the analysis area this script belongs to
ANALYSIS_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The datacard configuration is read through StatInference's loader, so a card that
# includes shared files (config/Datacards/DL/dl_spin0.yaml) also reads merged when this
# script is run by hand; PreprocessShapesTask already hands it the merged card.
sys.path.insert(0, ANALYSIS_PATH)
from StatInference.common.card_config import load_card_config  # noqa: E402
from StatInference.dc_make.member_reduction import MemberReduction  # noqa: E402

# sub-regions (Analysis/hist_booking.py) are named <region>_<sub-region>_m<MX>
WINDOW_REGION = re.compile(r"_[A-Za-z0-9]+_m[0-9]+$")


def analysis_file(path):
    return path if os.path.isabs(path) else os.path.join(ANALYSIS_PATH, path)


def cumulative(arr):
    return np.concatenate([[0.0], np.cumsum(arr)])


def in_range(c, i, j):
    """Sum of fine bins i..j from a cumulative array."""
    return c[j + 1] - c[i]


def window_mask(y_edges, low, high):
    """Flow-inclusive mask of the y (HME) bins inside [low, high]; a cut on the first (last)
    edge takes the underflow (overflow) too."""
    mask = np.zeros(len(y_edges) + 1, bool)
    mask[1:-1] = (y_edges[:-1] >= low - 1e-6) & (y_edges[1:] <= high + 1e-6)
    mask[0] = low <= y_edges[0] + 1e-6
    mask[-1] = high >= y_edges[-1] - 1e-6
    return mask


def project(hist, mask):
    """(values, variances) of a flow-inclusive 2D histogram summed over the masked y bins (of a
    1D histogram, with mask None, its own), the x flows folded into the first and last bin.
    """
    out = []
    for arr in (hist.values(flow=True), hist.variances(flow=True)):
        p = arr if mask is None else arr[:, mask].sum(axis=1)
        q = p[1:-1].copy()
        q[0] += p[0]
        q[-1] += p[-1]
        out.append(q)
    return tuple(out)


def negligible(y):
    """Variance of a templated bin: a relative MC-stat. error of 1e-3, since the template's own
    uncertainty (a shape nuisance) replaces the MC statistics."""
    return (1e-3 * np.asarray(y)) ** 2


def variation_suffixes(names, process):
    """'_<uncertainty>_Up|Down' of every variation of `process` among `names`."""
    return {
        n[len(process) :]
        for n in names
        if n.startswith(process + "_") and n.endswith(("_Up", "_Down"))
    }


class Card:
    """What the binning needs from the datacard configuration."""

    def __init__(self, path, era):
        cfg = load_card_config(path)
        self.eras = cfg.get("era_groups", {}).get(era, [era])
        self.channels = cfg["channels"]
        mapping = cfg.get("input_categories") or {}
        # card category -> its directory in the input (and output) files
        self.categories = {c: mapping.get(c, c) for c in cfg["categories"]}
        model = cfg["model"]
        self.param = model["parameters"][0]
        # (name, MemberReduction, card processes it applies to) of every member uncertainty
        self.member_uncs = []
        for u in cfg.get("uncertainties") or []:
            if isinstance(u, dict) and "members" in u:
                procs = u.get("processes") or []
                procs = [procs] if isinstance(procs, str) else list(procs)
                self.member_uncs.append(
                    (
                        u["name"],
                        MemberReduction.fromConfig(u["members"], u["name"]),
                        procs,
                    )
                )
        self.pattern = model["input_file_pattern"]
        # the process model and the uncertainties the preprocess step builds
        self.model = PreprocessModel(cfg)
        self.signals, self.backgrounds, self.data, masses = [], [], [], set()
        for p in cfg["processes"]:
            if isinstance(p, str):
                self.backgrounds.append(p)
                continue
            masses.update(p.get("param_values") or [])
            name = p.get("hist_name", p["process"])
            if p.get("is_signal"):
                self.signals.append(name)
            elif p.get("is_data"):
                if not p.get("is_asimov_data"):
                    self.data.append(name)
            else:
                self.backgrounds.append(name)
        self.masses = sorted(masses)

    def input_file(self, era, mass):
        return Template(self.pattern).substitute(ERA=era, **{self.param: mass})

    def directories(self, mass):
        """{card category: its directory in the input and output files} for one mass."""
        return {
            c: Template(d).substitute(**{self.param: mass})
            for c, d in self.categories.items()
        }

    def member_suffixes(self, names, process):
        """'_<variation>' of every member histogram of `process` among `names`; a member
        histogram with {process} takes the merged-histogram process name (the signals').
        """
        return set(self.member_suffix_uncs(names, process))

    def member_suffix_uncs(self, names, process, card_process=None):
        """{'_<variation>': member uncertainty} of member_suffixes(names, process); with
        `card_process`, of the member uncertainties the card applies to it only (a
        histogram name with {process} matches every member uncertainty using that form).
        """
        out = {}
        for unc_name, members, procs in self.member_uncs:
            if card_process and procs and not matches(card_process, procs):
                continue
            for m in members.all_members():
                s = "_" + members.histogram_name(unc_name, process, m)
                if process + s in names:
                    out[s] = unc_name
        return out

    def declared_member_uncs(self, card_process):
        """{'_<variation>': member uncertainty} of declared_member_suffixes(card_process)."""
        out = {}
        for unc_name, members, procs in self.member_uncs:
            if "{process}" in members.histogram:
                continue
            if procs and not matches(card_process, procs):
                continue
            for m in members.all_members():
                out["_" + members.histogram_name(unc_name, card_process, m)] = unc_name
        return out

    def declared_member_suffixes(self, card_process):
        """'_<variation>' of every member of the member uncertainties the card applies to
        `card_process` (exact name or ^regex, as StatInference matches them), for those
        named without {process}: the datacard maker reads them for that process in every
        category, so they have to exist even where their own merged-histogram process
        has no MC (dropped, or no events)."""
        return set(self.declared_member_uncs(card_process))

    def resolved(self, names, mass):
        return [Template(n).safe_substitute(**{self.param: mass}) for n in names]


class Binning:
    MEMBER_FALLBACKS_FILE = "member_nominal_fallbacks.json"

    def __init__(self, card, era, cfg, input_dir, output_dir, saved=None):
        """`cfg`: the binning configuration (None with `saved`); `saved`: the binning of this
        era from a binning.json ({mass: {channel: {category: record}}}), whose edges are
        applied instead of searched for (the gates of `cfg`, if given, only warn then).
        """
        self.card, self.era, self.input_dir, self.output_dir = (
            card,
            era,
            input_dir,
            output_dir,
        )
        self.cfg = cfg
        self.saved = saved
        if cfg is None and saved is None:
            raise ValueError("a binning configuration or saved edges are needed")
        cfg = cfg or {}
        # 2D inputs: the HME windows to cut out of them; 1D inputs are already windowed
        self.windows = (
            self.load_windows(analysis_file(cfg["windows"]))
            if cfg.get("windows")
            else None
        )
        self.member_suffix_seen = set()  # member variations met, kept out of the gates
        self.n_bins = cfg.get("n_bins")
        self.gates = dict(cfg["gates"]) if cfg.get("gates") else None
        if self.gates is not None:
            # A background holding at least exempt_fraction of its window's background has to
            # hold at least that fraction of the smallest background a bin may have: its floor
            # is not a free number but min_bkg x exempt_fraction (0.2 x 0.05 = 0.01).
            self.gates["min_each"] = (
                self.gates["min_bkg"] * self.gates["exempt_fraction"]
            )
        model = card.model
        self.members = {b: model.members[b] for b in card.backgrounds}
        # backgrounds outside the gates (preprocess: gates: false): binned, never gating
        self.ungated = set(model.ungated)
        # control regions: n bins of equal total background each (1 = the whole window)
        self.cr_bins = dict(cfg.get("control_region_bins") or {})
        self.lowmass = model.lowmass
        self.dy_template = model.dy_template
        self.pooled = (
            {}
        )  # (mass, directory, channels) -> fitted DY shape of fit-only windows
        self.member_uncs = model.member_uncs
        self.record = {}
        # variations of a summed background in which a member enters at its nominal (see
        # build_processes), one entry per (mass, era, channel, category, process, variation)
        # naming the members at their nominal; written to MEMBER_FALLBACKS_FILE next to
        # binning.json
        self.member_fallbacks = {}

    @staticmethod
    def window_key(directory):
        """The windows file keys a category by its base name: SR/res2b -> res2b, and so
        does every region of that category (TT_CR/res2b -> res2b)."""
        return directory.rsplit("/", 1)[-1]

    @staticmethod
    def region(directory):
        """SR/res2b -> SR, TT_CR/res2b -> TT_CR; a sub-region is its base region
        (SR_HMESub_m500/res2b -> SR)."""
        region = directory.rsplit("/", 1)[0] if "/" in directory else ""
        return WINDOW_REGION.sub("", region)

    @staticmethod
    def load_windows(path):
        """{mass: {category: window}} of a windows file: `windows:` ([low, high] or a box), or
        a sub-region cuts file's `cuts:` (config/sub_regions/hme_DL_v2610.yaml)."""
        data = yaml.safe_load(open(path))
        for key in ("windows", "cuts"):
            if key in data:
                return data[key]
        raise ValueError(f"{path}: no `windows:` or `cuts:`")

    def window(self, mass, directory):
        """The HME (low, high) window of a category for 2D inputs, None for 1D. A window
        file in box form ({DeepHME_mass: [low, high]}) gives its one variable's.
        """
        if self.windows is None:
            return None
        w = self.windows[mass][self.window_key(directory)]
        if isinstance(w, dict):
            if len(w) != 1:
                raise ValueError(
                    f"windows: a box over {sorted(w)} cannot cut a 2D histogram's y axis"
                )
            w = next(iter(w.values()))
        return tuple(w)

    def lowmass_applies(self, channel, category):
        """Whether the low-mass DY estimate replaces the low-mass MC here (the scope of the
        uncertainty with preprocess: lowmass_dy)."""
        return self.card.model.lowmass_applies(channel, category)

    def template_mode(self, channel, category):
        """'tail', 'fit_only' or None: how the DY template replaces the DY MC of a category
        (the uncertainty with preprocess: dy_template covering it)."""
        return self.card.model.template(channel, category)[0]

    def pooled_shape(self, mass, channel, category, directory, files, window, x):
        """(channels fitted, (shape, up, down)) of the fit-only DY template, each normalised to
        the nominal's sum: one fit to the DY MC summed over the eras and over the channels pooled
        with `channel`."""
        t = self.dy_template
        group = next(
            (tuple(g) for g in t["pool"] if channel in g),
            (channel,),
        )
        key = (mass, directory, group)
        if key not in self.pooled:
            proc = t["process"]
            y, w = np.zeros(len(x)), np.zeros(len(x))
            for ch in group:
                lowmass = self.lowmass_applies(ch, category)
                raw, _ = self.read(
                    files, ch, directory, window, only=set(self.members[proc])
                )
                for r in raw.values():
                    p = self.build_processes(r, category, lowmass, mass).get(proc)
                    if p:
                        y, w = y + p[""][0], w + p[""][1]
            # the shape only: normalised below, and apply_template adds each channel's own yield
            # statistics, so the pooled window's normalisation statistics stay out of the band
            tmpl, (up, down), ok = fit_template(
                x, y, np.maximum(w, 0.0), core_rel=0.0, **t.get("fit", {})
            )
            if not ok:
                raise RuntimeError(
                    f"dy_template: the {proc} fit of {'+'.join(group)} {directory} "
                    f"MX={mass} failed"
                )
            norm = tmpl.sum()
            self.pooled[key] = (tmpl / norm, up / norm, down / norm)
        return group, self.pooled[key]

    def apply_template(
        self, mode, per_era, raw, mass, channel, category, directory, files, window, x
    ):
        """Replace the DY MC of every era by its smooth template (in place); returns the
        fit-only shape (None for 'tail').

        tail: each MC member summed over the eras, raw below its fitted peak and fitted above
          (DYTemplate.tail_template); the members' templates add up to DY. The raw part keeps
          its MC statistical error.
        fit_only: one pooled fit (pooled_shape) times the window's DY MC; the band adds that
          yield's own MC statistical error (1 / sqrt(N_eff) of this channel's DY).
        The total is shared out to the eras by their share_by window yield. Each DY variation of
        an era is the template times that era's (varied / nominal) window yield, except a member
        uncertainty, which moves its own member's template (tail). The template's band is the
        shape nuisance of the uncertainty with preprocess: dy_template covering this channel and
        category; the fitted part's MC statistical error is negligible (the band replaces it).
        """
        t = self.dy_template
        proc = t["process"]
        eras = [e for e, p in per_era.items() if proc in p]
        if not eras:
            return None
        zero = np.zeros(len(x))
        fit = t.get("fit", {})
        member_tmpl, shape = {}, None
        raw_var = (
            zero  # MC variance of the bins kept raw (tail mode, below the tail start)
        )
        if mode == "tail":
            members = [
                m
                for m in self.members[proc]
                if m not in self.dropped_in(category)
                and any(m in raw[e] for e in eras)
                and not (
                    self.lowmass_applies(channel, category)
                    and m == self.lowmass["process"]
                )
            ]
            total, up, down = zero, zero, zero
            for m in members:
                y = sum((raw[e][m][0] for e in eras if m in raw[e]), zero)
                w = sum((raw[e][m][1] for e in eras if m in raw[e]), zero)
                w = np.maximum(w, 0.0)
                tmpl, (u, d), tail, ok = tail_template(x, y, w, **fit)
                if not ok:
                    raise RuntimeError(
                        f"dy_template: the {m} fit of {channel}/{directory} MX={mass} "
                        "failed"
                    )
                member_tmpl[m] = tmpl
                total, up, down = total + tmpl, up + u, down + d
                raw_var = raw_var + np.where(tail, 0.0, w)
        else:
            _, (shape, s_up, s_down) = self.pooled_shape(
                mass, channel, category, directory, files, window, x
            )
            n = sum(float(per_era[e][proc][""][0].sum()) for e in eras)
            w_n = sum(float(per_era[e][proc][""][1].sum()) for e in eras)
            # this channel's yield: its own MC statistical error, on top of the pooled band
            norm = 1.0 / np.sqrt(max(n * n / w_n, 1.0)) if n > 0 and w_n > 0 else 0.0
            total = shape * n
            rel_up = np.where(shape > 0, s_up / np.maximum(shape, 1e-300) - 1.0, 0.0)
            rel_dn = np.where(shape > 0, 1.0 - s_down / np.maximum(shape, 1e-300), 0.0)
            up = total * (1.0 + np.minimum(np.hypot(rel_up, norm), 1.0))
            down = total * (1.0 - np.minimum(np.hypot(rel_dn, norm), 1.0))

        by = {
            e: max(float(raw[e].get(t["share_by"], (zero,))[0].sum()), 0.0)
            for e in eras
        }
        by_total = sum(by.values())
        member_shift = {}  # suffix -> template change of a member uncertainty
        for unc, terms in self.member_uncs.items():
            if any(m in member_tmpl for m, _ in terms):
                for k, direction in ((0, "Down"), (1, "Up")):
                    member_shift[f"_{unc}_{direction}"] = sum(
                        (v[k] * member_tmpl[m] for m, v in terms if m in member_tmpl),
                        zero,
                    )
        nuisance = "_" + self.card.model.template(channel, category)[1]
        # a variation scales the template by varied / nominal window yield, summed over the eras
        # that have the variation: one era's own ratio, with few heavy events, is noisy; an era's
        # own nuisance (e.g. _2022) is still only that era's
        ratio = {}
        for s in set().union(*(set(per_era[e][proc]) for e in eras)) - {""}:
            has = [e for e in eras if s in per_era[e][proc]]
            nom = sum(float(per_era[e][proc][""][0].sum()) for e in has)
            var = sum(float(per_era[e][proc][s][0].sum()) for e in has)
            ratio[s] = max(var / nom, 0.0) if nom > 0 else 1.0
        for e in eras:
            share = by[e] / by_total if by_total > 0 else 1.0 / len(eras)
            shapes = per_era[e][proc]
            new = {}
            for s, (y, _) in shapes.items():
                r = 1.0
                if s in member_shift:
                    v = share * (total + member_shift[s])
                else:
                    r = ratio.get(s, 1.0) if s else 1.0
                    v = share * total * r
                new[s] = (v, negligible(v) + share * raw_var * r * r)
            for direction, v in (("Up", up), ("Down", down)):
                new[f"{nuisance}_{direction}"] = (
                    share * v,
                    negligible(share * v) + share * raw_var,
                )
            per_era[e][proc] = new
        return shape

    def read(self, files, channel, directory, window, only=None):
        """{era: {merged-histogram name: (values, variances)}} of one category, projected on
        `window`, plus the DNN-score bin edges; `only`: just these names (nominals)."""
        out, x_edges = {}, None
        for era, f in files.items():
            d = f[f"{channel}/{directory}"]
            names = d.keys(recursive=False, cycle=False)
            if only is not None:
                names = [n for n in names if n in only]
            if not names:
                out[era] = {}
                continue
            first = d[names[0]]
            x_edges = first.axes[0].edges()
            dims = len(first.axes)
            if (window is None) != (dims == 1):
                raise RuntimeError(
                    f"{channel}/{directory}: {dims}D input histograms, but the binning "
                    "configuration "
                    + ("has no `windows`" if window is None else "has `windows`")
                    + " (windows are for 2D inputs only)"
                )
            mask = (
                None if window is None else window_mask(first.axes[1].edges(), *window)
            )
            out[era] = {n: project(d[n], mask) for n in names}
        return out, x_edges

    def dropped_in(self, category):
        """Inputs left out of a card category (preprocess: drop of the card's backgrounds)."""
        return self.card.model.dropped_in(category)

    def build_processes(self, raw, category, lowmass, mass, where=None):
        """{output process: {suffix: (values, variances)}} of one era, suffix '' = nominal.

        With `lowmass` the low-mass member's MC is left out of its output process here (which
        keeps that member's variations, so it exists even if the member was its only one); the
        estimate is added per bin range from the transfer (see bin_window).

        `where`, (era, channel): record in member_fallbacks every variation in which a member,
        or the whole process, enters at its nominal."""
        dropped = self.dropped_in(category)
        out = {}
        for proc, members in self.members.items():
            members = [m for m in members if m in raw and m not in dropped]
            if not members:
                continue
            mc_members = members
            if lowmass and proc == self.lowmass["output"]:
                mc_members = [m for m in members if m != self.lowmass["process"]]
            suffixes = set().union(*(variation_suffixes(raw, m) for m in members))
            member_suffixes = set()
            owner = (
                {}
            )  # '_<variation>' -> the member uncertainty of `proc` it belongs to
            for m in members:
                found = self.card.member_suffixes(raw, m)
                self.member_suffix_seen |= found
                member_suffixes |= found
                owner.update(self.card.member_suffix_uncs(raw, m, card_process=proc))
            suffixes |= member_suffixes
            zero = np.zeros_like(raw[members[0]][0])
            shapes = {}
            for s in [""] + sorted(suffixes):
                parts = [raw.get(m + s, raw[m]) for m in mc_members]
                shapes[s] = (
                    sum((p[0] for p in parts), zero),
                    sum((p[1] for p in parts), zero),
                )
            if where is not None:
                for s in sorted(suffixes):
                    lacking = [m for m in mc_members if m + s not in raw]
                    if s in member_suffixes:
                        nuisance, kind = owner.get(s, s[1:]), "member"
                    else:
                        nuisance, kind = re.sub(r"_(Up|Down)$", "", s[1:]), "up_down"
                    self.note_member_fallback(
                        where,
                        mass,
                        category,
                        proc,
                        nuisance,
                        s,
                        "member_lacks_variation",
                        raw,
                        mc_members,
                        lacking,
                        kind,
                    )
            # a member uncertainty declared for this process, whose own process has no
            # MC here: the nominal, as for the member values below
            declared = self.card.declared_member_uncs(proc)
            for s in sorted(set(declared) - set(shapes)):
                shapes[s] = shapes[""]
                self.member_suffix_seen.add(s)
                if where is not None:
                    self.note_member_fallback(
                        where,
                        mass,
                        category,
                        proc,
                        declared[s],
                        s,
                        "declared_member_without_mc",
                        raw,
                        mc_members,
                        mc_members,
                        "member",
                    )
            for unc, terms in self.member_uncs.items():
                if not any(m in self.members[proc] for m, _ in terms):
                    continue  # not this process's uncertainty
                terms = [(m, v) for m, v in terms if m in mc_members]
                if not terms:
                    # its members have no MC here (no events, dropped, or the low-mass
                    # estimate alone, which enters through its factor): the variation is the
                    # nominal, so a card declaring it in every category still finds it
                    for direction in ("Down", "Up"):
                        shapes[f"_{unc}_{direction}"] = shapes[""]
                        if where is not None:
                            self.note_member_fallback(
                                where,
                                mass,
                                category,
                                proc,
                                unc,
                                f"_{unc}_{direction}",
                                "member_value_without_mc",
                                raw,
                                mc_members,
                                mc_members,
                                "member_value",
                            )
                    continue
                for k, direction in ((0, "Down"), (1, "Up")):
                    y = shapes[""][0] + sum(v[k] * raw[m][0] for m, v in terms)
                    shapes[f"_{unc}_{direction}"] = (y, shapes[""][1])
            out[proc] = shapes
        for name in self.card.resolved(self.card.signals, mass):
            if name in raw:
                found = self.card.member_suffixes(raw, name)
                self.member_suffix_seen |= found
                out[name] = {
                    s: raw[name + s]
                    for s in [""] + sorted(variation_suffixes(raw, name) | found)
                }
        for name in self.card.data:
            if name in raw:
                out[name] = {
                    s: raw[name + s]
                    for s in [""] + sorted(variation_suffixes(raw, name))
                }
        return out

    def note_member_fallback(
        self,
        where,
        mass,
        category,
        proc,
        nuisance,
        suffix,
        reason,
        raw,
        mc_members,
        lacking,
        kind,
    ):
        """Count, per nuisance of `proc`, its variations (`suffix`) and the members of
        `proc` that enter each at their nominal (`lacking`, may be empty); see
        member_fallback_records for what is written."""
        era, channel = where
        key = (str(mass), era, channel, category, proc, nuisance)
        g = self.member_fallbacks.get(key)
        if g is None:
            nominal = {m: float(np.sum(raw[m][0])) for m in mc_members}
            g = self.member_fallbacks[key] = {
                "mass": mass,
                "era": era,
                "channel": channel,
                "category": category,
                "process": proc,
                "nuisance": nuisance,
                "kind": kind,
                "reasons": set(),
                "variations": set(),
                "missing": {},
                "member_nominal_integrals": nominal,
            }
        if suffix in g["variations"]:
            return
        g["variations"].add(suffix)
        if lacking:
            g["reasons"].add(reason)
        for m in lacking:
            g["missing"][m] = g["missing"].get(m, 0) + 1

    def member_fallback_records(self):
        """One record per (mass, era, channel, category, process, nuisance) in which a
        member enters at its nominal, sorted. Per such member: `lacks_all` if it has none
        of the nuisance's variations (the nuisance is not on that member: by construction
        for one defined per member process), `lacks_some` if it has some but not all of
        them (a gap); with its share of the process's nominal yield in the window."""
        records = []
        for key in sorted(self.member_fallbacks):
            g = self.member_fallbacks[key]
            if not g["missing"]:
                continue
            n = len(g["variations"])
            nominal = g["member_nominal_integrals"]
            total = sum(nominal.values())
            records.append(
                {
                    **{
                        k: g[k]
                        for k in ("mass", "era", "channel", "category", "process")
                    },
                    "nuisance": g["nuisance"],
                    "kind": g["kind"],
                    "reasons": sorted(g["reasons"]),
                    "n_variations": n,
                    "members": {
                        m: {
                            "status": "lacks_all" if c == n else "lacks_some",
                            "variations_missing": c,
                            "share_of_nominal": nominal[m] / total if total else None,
                        }
                        for m, c in sorted(g["missing"].items())
                    },
                    "members_with_all": sorted(set(nominal) - set(g["missing"])),
                }
            )
        return records

    def lowmass_factors(self, suffixes):
        """How the low-mass estimate enters each DY variation: at its nominal, scaled by a
        member uncertainty on the low-mass process, or 2x / 0x for its own nuisance."""
        factors = {}
        lm = self.lowmass
        for s in suffixes:
            f = 1.0
            for unc, terms in self.member_uncs.items():
                for k, direction in ((0, "Down"), (1, "Up")):
                    if s == f"_{unc}_{direction}":
                        f += sum(v[k] for m, v in terms if m == lm["process"])
            factors[s] = f
        down, up = lm["nuisance_factors"]
        factors[f"_{lm['nuisance']}_Up"] = float(up)
        factors[f"_{lm['nuisance']}_Down"] = float(down)
        return factors

    def add_cr_shape(self, per_era, channel, category):
        """The DNN-shape uncertainties of a control region's main process (the uncertainties with
        preprocess: cr_tilt covering the category): a linear tilt along the DNN score, nominal x
        (1 +- size x (2t - 1)), t from 0 to 1 between the fine bins holding 1% and 99% of that
        process's yield in the window (eras summed). It is a variation of that process like any
        other, named after its uncertainty, so the gates and the writer treat it as such. It lets the binned control region's data / MC slope along the
        score be absorbed there instead of pulling the shape nuisances it shares with the SR. Each
        tilted variation is rescaled to the nominal's window total (eras summed), so it moves the
        shape only: the yield is the normalisations' (CMS_bbww_norm_*).
        """
        for name, proc, size in self.card.model.tilts(channel, category):
            self.add_tilt(per_era, name, proc, size)

    @staticmethod
    def add_tilt(per_era, name, proc, size):
        parts = [p[proc][""][0] for p in per_era.values() if proc in p]
        if not parts:
            return
        total = sum(parts)
        c = np.cumsum(np.clip(total, 0.0, None))
        if c[-1] <= 0:
            return
        lo = int(np.searchsorted(c, 0.01 * c[-1]))
        hi = max(int(np.searchsorted(c, 0.99 * c[-1])), lo + 1)
        t = np.clip((np.arange(len(c)) - lo) / (hi - lo), 0.0, 1.0)
        tilt = float(size) * (2.0 * t - 1.0)
        factors = {}
        for sign, direction in ((1, "Up"), (-1, "Down")):
            f = 1.0 + sign * tilt
            tilted = float((total * f).sum())
            factors[direction] = f * (
                float(total.sum()) / tilted if tilted > 0 else 1.0
            )
        for p in per_era.values():
            if proc not in p:
                continue
            v, w = p[proc][""]
            for direction, f in factors.items():
                p[proc][f"_{name}_{direction}"] = (v * f, w * f * f)

    def saved_record(self, mass, channel, category):
        """The saved binning.json record of a window (with --edges), else None."""
        if self.saved is None:
            return None
        try:
            return self.saved[str(mass)][channel][category]
        except KeyError:
            raise RuntimeError(
                f"--edges: no saved binning for MX={mass} {channel}/{category}"
            ) from None

    @staticmethod
    def saved_bins(record, x_edges, mass, channel, category):
        """(bins as fine-bin index ranges, target) of a saved record; its edges have to be
        edges of the input's fine binning, spanning all of it."""
        (piece,) = record["slices"]
        edges = piece["edges"]
        idx = []
        for e in edges:
            i = int(np.argmin(np.abs(x_edges - e)))
            if abs(x_edges[i] - e) > 1e-9 * max(1.0, abs(e)):
                raise RuntimeError(
                    f"--edges: MX={mass} {channel}/{category}: edge {e} is not an edge of "
                    "the input's fine binning"
                )
            idx.append(i)
        if idx[0] != 0 or idx[-1] != len(x_edges) - 1 or idx != sorted(set(idx)):
            raise RuntimeError(
                f"--edges: MX={mass} {channel}/{category}: the edges {edges} do not span "
                f"the input's [{x_edges[0]}, {x_edges[-1]}] in increasing order"
            )
        bins = [(idx[k], idx[k + 1] - 1) for k in range(len(idx) - 1)]
        return bins, record.get("n_bins_target", len(bins))

    def bin_window(self, mass, channel, category, directory, files):
        key = self.window_key(directory)
        window = self.window(mass, directory)
        if window is not None and self.saved is not None:
            saved_y = self.saved_record(mass, channel, category)["slices"][0].get(
                "y_range"
            )
            if saved_y and any(abs(a - b) > 1e-6 for a, b in zip(saved_y, window)):
                raise RuntimeError(
                    f"--edges: MX={mass} {channel}/{category}: the saved edges were made in "
                    f"the HME window {saved_y}, the binning configuration has {list(window)}"
                )
        if window is None and self.windows is None and self.saved is not None:
            # 2D inputs with saved edges only: the window the edges were made in
            y_range = self.saved_record(mass, channel, category)["slices"][0].get(
                "y_range"
            )
            window = tuple(y_range) if y_range else None
        raw, x_edges = self.read(files, channel, directory, window)
        nb = len(x_edges) - 1
        lowmass = self.lowmass_applies(channel, category)
        per_era = {
            e: self.build_processes(r, category, lowmass, mass, where=(e, channel))
            for e, r in raw.items()
        }
        x = 0.5 * (x_edges[1:] + x_edges[:-1])
        mode = self.template_mode(channel, category)
        template_shape = None
        raw_dy = None
        if mode:
            # the raw MC the template replaces, summed over the eras: checked against the
            # template in the final bins (template_pulls)
            proc = self.dy_template["process"]
            parts = [p[proc][""] for p in per_era.values() if proc in p]
            raw_dy = (sum(p[0] for p in parts), sum(p[1] for p in parts))
            template_shape = self.apply_template(
                mode, per_era, raw, mass, channel, category, directory, files, window, x
            )
        self.add_cr_shape(per_era, channel, category)
        bkgs = [b for b in self.members if any(b in p for p in per_era.values())]
        signals = self.card.resolved(self.card.signals, mass)

        def summed(proc, s):
            parts = [p[proc].get(s, p[proc][""]) for p in per_era.values() if proc in p]
            return sum(p[0] for p in parts), sum(p[1] for p in parts)

        suffixes = {
            b: sorted(
                set().union(*(set(p[b]) for p in per_era.values() if b in p)) - {""}
            )
            for b in bkgs
        }
        L, factors = None, {}
        lm_out = self.lowmass["output"] if self.lowmass else None
        if lowmass and lm_out in bkgs:
            lm = self.lowmass
            # the reference category of the same region, projected on THIS category's window
            ref_dir = f"{directory.rsplit('/', 1)[0]}/{lm['reference']}"
            if ref_dir not in self.card.directories(mass).values():
                raise RuntimeError(
                    f"lowmass_dy: reference {ref_dir} of {directory} is not a datacard "
                    "category input"
                )
            ref, _ = self.read(
                files, channel, ref_dir, window, only={lm["process"], lm["transfer"]}
            )
            zero = np.zeros(nb)
            low = [
                sum(r.get(lm["process"], (zero, zero))[k] for r in ref.values())
                for k in (0, 1)
            ]
            transfer = [
                sum(r.get(lm["transfer"], (zero, zero))[k] for r in ref.values())
                for k in (0, 1)
            ]
            c_low, c_low_w = cumulative(low[0]), cumulative(np.maximum(low[1], 0.0))
            c_tr = cumulative(transfer[0])
            # the transfer sample in this category itself
            m50_here = {
                e: r.get(lm["transfer"], (zero, zero))[0] for e, r in raw.items()
            }
            if mode == "fit_only":
                # its template: the output process's MC here is the transfer sample
                m50_here = {
                    e: p[lm_out][""][0] if lm_out in p else zero
                    for e, p in per_era.items()
                }
            c_m50 = cumulative(sum(m50_here.values()))

            def estimate(i, j):
                """(low-mass DY, its variance) over fine bins i..j"""
                t = in_range(c_tr, i, j)
                if j < i or t <= 0:
                    return 0.0, 0.0
                r = in_range(c_m50, i, j) / t
                return in_range(c_low, i, j) * r, in_range(c_low_w, i, j) * r * r

            L = estimate
            if template_shape is not None:
                # the window's double ratio with a smooth DNN shape: fit(low-mass, reference) x
                # the template here / fit(transfer, reference)
                shape = lowmass_boost_shape(
                    x,
                    (low[0], np.maximum(low[1], 0.0)),
                    (transfer[0], np.maximum(transfer[1], 0.0)),
                    template_shape,
                    **self.dy_template.get("fit", {}),
                )
                c_fine = cumulative(shape * estimate(0, nb - 1)[0])

                def smooth(i, j):
                    v = in_range(c_fine, i, j) if j >= i else 0.0
                    return v, float(negligible(v))

                L = smooth
            factors = self.lowmass_factors(suffixes[lm_out])
            suffixes[lm_out] = sorted(set(suffixes[lm_out]) | set(factors))

        series = {
            b: {
                s: tuple(cumulative(a) for a in summed(b, s))
                for s in [""] + suffixes[b]
            }
            for b in bkgs
        }
        signal = np.zeros(nb)
        for s in signals:
            if any(s in p for p in per_era.values()):
                signal = signal + summed(s, "")[0]
        c_sig = cumulative(signal)

        def get(b, s, i, j):
            c = series[b][s if s in series[b] else ""]
            y, w = in_range(c[0], i, j), in_range(c[1], i, j)
            if L is not None and b == lm_out:
                lv, lw = L(i, j)
                f = factors.get(s, 1.0)
                # the estimate scaled by f: its variance by f^2 (none for f = 0)
                y, w = y + f * lv, w + f * f * lw
            return y, w

        # the gates hold for the nominal and the Up/Down variations; a member of a member
        # uncertainty is not a variation on its own (the datacard maker reduces them). A
        # background with `gates: false` takes no part in them: the bins are those without it.
        gate_bkgs = [b for b in bkgs if b not in self.ungated]
        gated = {
            b: [s for s in suffixes[b] if s not in self.member_suffix_seen]
            for b in gate_bkgs
        }
        g = self.gates
        totals = {b: get(b, "", 0, nb - 1)[0] for b in gate_bkgs}
        exempt = (
            {
                b
                for b in gate_bkgs
                if totals[b] < g["exempt_fraction"] * sum(totals.values())
            }
            if g
            else set()
        )

        def failure(i, j):
            """Why fine bins i..j fail the gates, or None if they pass."""
            nominal = {b: get(b, "", i, j) for b in gate_bkgs}
            bt = sum(v[0] for v in nominal.values())
            bw = sum(v[1] for v in nominal.values())
            if bt < g["min_bkg"] or bw <= 0 or bt * bt / bw < g["min_bkg_neff"]:
                return f"total background {bt:.3g}, N_eff {bt * bt / bw if bw > 0 else 0:.2f}"
            for b in gate_bkgs:
                y, w = nominal[b]
                if y < -1e-12:
                    return f"{b} {y:.3g} < 0"
                strict = b not in exempt
                if strict and (
                    y <= g["min_each"] or w <= 0 or y * y / w < g["min_each_neff"]
                ):
                    return f"{b} {y:.3g}, N_eff {y * y / w if w > 0 else 0:.2f}"
                for s in gated[b]:
                    yv, wv = get(b, s, i, j)
                    if yv < -1e-12:
                        return f"{b}{s} {yv:.3g} < 0"
                    if strict and (wv <= 0 or yv * yv / wv < g["min_variation_neff"]):
                        return f"{b}{s} N_eff {yv * yv / wv if wv > 0 else 0:.2f}"
            return None

        def negative(i, j):
            """The first background (nominal or variation) below 0 in fine bins i..j, or None.
            failure() can stop at an earlier gate, so its message does not say whether one is.
            """
            for b in gate_bkgs:
                for s in [""] + gated[b]:
                    y = get(b, s, i, j)[0]
                    if y < -1e-12:
                        return f"{b}{s} {y:.3g} < 0"
            return None

        def passes(i, j):
            return failure(i, j) is None

        def search():
            """(bins, target): from the top of the score down, each bin as narrow as the gates
            allow. SR: bins of equal signal. Control regions carry no signal: bins of equal total
            background (control_region_bins), so they constrain the shapes along the score too.
            """
            region = self.region(directory)
            is_cr = region in self.cr_bins
            n = int(self.cr_bins[region]) if is_cr else self.n_bins[mass][key]
            c_share = (
                cumulative(
                    np.clip(sum(summed(b, "")[0] for b in bkgs), 0.0, None)
                    if bkgs
                    else np.zeros(nb)
                )
                if is_cr
                else c_sig
            )
            bins, hi = [], nb - 1
            # from the top of the score down, each bin as narrow as the gates allow
            while hi >= 0 and len(bins) < n - 1:
                target = in_range(c_share, 0, hi) / (n - len(bins))
                found = next(
                    (
                        i
                        for i in range(hi, -1, -1)
                        if in_range(c_share, i, hi) >= target and passes(i, hi)
                    ),
                    None,
                )
                if found is None or found == 0:
                    break
                bins.append((found, hi))
                hi = found - 1
            if hi >= 0:
                # the rest of the window is the lowest bin; merge upwards until it passes
                last = (0, hi)
                while not passes(*last):
                    if not bins:
                        why = failure(0, nb - 1)
                        neg = negative(0, nb - 1)
                        if neg:
                            # a negative background cannot be written, at any binning
                            raise RuntimeError(
                                f"{channel}/{directory} MX={mass}: the whole window fails "
                                f"the gates: {why}; {neg}"
                            )
                        # too few events for any finer binning: the window is one bin
                        print(
                            f"WARNING: {channel}/{directory} MX={mass}: the whole window "
                            f"fails the gates ({why}); it is one bin",
                            flush=True,
                        )
                        break
                    last = (0, bins.pop()[1])
                bins.append(last)
            bins.sort()
            return bins, n

        saved = self.saved_record(mass, channel, category)
        if saved is not None:
            # saved edges, applied as they are; the gates (if configured) only warn
            bins, n = self.saved_bins(saved, x_edges, mass, channel, category)
            for k, (i, j) in enumerate(bins if g else []):
                why = failure(i, j)
                if why:
                    print(
                        f"WARNING: {channel}/{directory} MX={mass}: saved bin {k} fails "
                        f"the gates: {why}",
                        flush=True,
                    )
        else:
            bins, n = search()
        edges = [float(x_edges[i]) for i, _ in bins] + [float(x_edges[-1])]

        self.record.setdefault(str(mass), {}).setdefault(channel, {})[category] = {
            "slices": [
                (
                    {"edges": edges}
                    if window is None
                    else {
                        "y_range": [float(window[0]), float(window[1])],
                        "edges": edges,
                    }
                )
            ],
            "n_bins_target": n,
            "n_bins": len(bins),
            "signal": [float(in_range(c_sig, i, j)) for i, j in bins],
            "background": [
                float(sum(get(b, "", i, j)[0] for b in bkgs)) for i, j in bins
            ],
        }
        if raw_dy is not None:
            self.check_template(
                raw_dy, summed, bins, mass, channel, directory, category, key
            )

        # the low-mass estimate is shared out to the eras by their M>50 yield in each bin
        # (a negative era sum counts as none, so every share is in [0, 1])
        lowmass_by_era = {}
        if L is not None:
            m50 = m50_here
            for e in m50:
                vals = []
                for i, j in bins:
                    part = {x_: max(float(m50[x_][i : j + 1].sum()), 0.0) for x_ in m50}
                    tot = sum(part.values())
                    share = part[e] / tot if tot > 0 else 1.0 / len(m50)
                    lv, lw = L(i, j)
                    vals.append((lv * share, lw * share))
                lowmass_by_era[e] = vals
        return per_era, bins, edges, factors, lowmass_by_era

    def check_template(
        self, raw_dy, summed, bins, mass, channel, directory, category, key
    ):
        """Pull of the raw DY MC against its template in each final bin,
        (raw - template) / sqrt(raw MC variance + template band^2), into binning.json
        (template_pulls); a warning when one is beyond dy_template.guard_sigma. The comparison is
        in the final bins of this window, so a template that departs from its MC where the limit
        is set shows up here."""
        t = self.dy_template
        proc = t["process"]
        tmpl, _ = summed(proc, "")
        up, _ = summed(proc, f"_{self.card.model.template(channel, category)[1]}_Up")
        pulls = []
        for i, j in bins:
            r, v = float(raw_dy[0][i : j + 1].sum()), float(raw_dy[1][i : j + 1].sum())
            y, u = float(tmpl[i : j + 1].sum()), float(up[i : j + 1].sum())
            err = np.sqrt(max(v, 0.0) + (u - y) ** 2)
            pulls.append(round((r - y) / err, 3) if err > 0 else 0.0)
        self.record[str(mass)][channel][category]["template_pulls"] = pulls
        limit = t["guard_sigma"]
        bad = [(k, p) for k, p in enumerate(pulls) if abs(p) > limit]
        if bad:
            print(
                f"WARNING: {channel}/{directory} MX={mass}: the DY template is more than "
                f"{limit} sigma from the raw MC in bins {bad} (bin, pull; highest score "
                "last)",
                flush=True,
            )

    def run_mass(self, mass):
        """Bin and write every window of one mass; returns its binning.json record."""
        card = self.card
        files = {
            e: uproot.open(os.path.join(self.input_dir, card.input_file(e, mass)))
            for e in card.eras
        }
        out = {}
        reached = {}
        try:
            for e in card.eras:
                path = os.path.join(self.output_dir, card.input_file(e, mass))
                os.makedirs(os.path.dirname(path), exist_ok=True)
                out[e] = ROOT.TFile(path, "RECREATE")
            for channel in card.channels:
                for category, directory in card.directories(mass).items():
                    per_era, bins, edges, factors, lowmass_by_era = self.bin_window(
                        mass, channel, category, directory, files
                    )
                    reached[f"{channel}/{category}"] = len(bins)
                    for e, procs in per_era.items():
                        self.write(
                            out[e].mkdir(f"{channel}/{directory}", "", True),
                            procs,
                            bins,
                            edges,
                            factors,
                            lowmass_by_era.get(e),
                            self.lowmass["output"] if self.lowmass else None,
                        )
        finally:
            # outputs and inputs alike: with --jobs 1 every mass runs in this one process
            for f in out.values():
                f.Close()
            for f in files.values():
                f.close()
            self.pooled.clear()
        print(f"MX={mass}: bins per window {json.dumps(reached)}", flush=True)
        return self.record.get(str(mass), {})

    def run(self, jobs=1):
        """Every mass of the card, `jobs` at a time (each mass in its own process)."""
        masses = self.card.masses
        if jobs > 1 and len(masses) > 1:
            args = [
                (
                    self.card,
                    self.era,
                    self.cfg,
                    self.input_dir,
                    self.output_dir,
                    self.saved,
                    m,
                )
                for m in masses
            ]
            # spawned, not forked: ROOT's state does not survive a fork
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(min(jobs, len(masses)), mp_context=ctx) as pool:
                for mass, (record, fallbacks) in zip(masses, pool.map(_run_mass, args)):
                    self.record[str(mass)] = record
                    self.member_fallbacks.update(fallbacks)
        else:
            for mass in masses:
                self.run_mass(mass)
        with open(os.path.join(self.output_dir, "binning.json"), "w") as f:
            json.dump({"binning": {self.era: self.record}}, f, indent=1)
        self.write_member_fallbacks()

    def write_member_fallbacks(self):
        """member_fallback_records() as one JSON list, and a summary line per (process,
        nuisance, member, status): a warning for the gaps (lacks_some)."""
        records = self.member_fallback_records()
        path = os.path.join(self.output_dir, self.MEMBER_FALLBACKS_FILE)
        with open(path, "w") as f:
            json.dump(records, f, indent=1)
        summary = {}
        for r in records:
            for m, s in r["members"].items():
                k = (s["status"], r["process"], r["nuisance"], m)
                summary[k] = summary.get(k, 0) + 1
        for (status, proc, nuisance, m), n in sorted(summary.items()):
            what = (
                "lacks some of its variations: a gap"
                if status == "lacks_some"
                else "has none of it: enters at its nominal"
            )
            print(
                f"{'WARNING: ' if status == 'lacks_some' else ''}{proc} {nuisance}: "
                f"member {m} {what} ({n} window(s) x era(s))"
            )
        print(
            f"{len(records)} (window, era, process, nuisance) with a member at its "
            f"nominal, listed in {path}",
            flush=True,
        )

    @staticmethod
    def write(directory, procs, bins, edges, factors, lowmass, lowmass_process):
        """One era's histograms of a category: the variations that era's input has, and
        for the process carrying the low-mass estimate also its own variations (every era).
        """
        directory.cd()
        edges = np.array(edges, dtype=float)

        def hist(name, y, w):
            h = ROOT.TH1D(name, name, len(edges) - 1, edges)
            h.Sumw2()
            for k, (i, j) in enumerate(bins, start=1):
                h.SetBinContent(k, float(y[i : j + 1].sum()))
                h.SetBinError(k, float(np.sqrt(max(w[i : j + 1].sum(), 0.0))))
            return h

        for proc, shapes in procs.items():
            names = set(shapes) - {""}
            carries_estimate = proc == lowmass_process and lowmass is not None
            if carries_estimate:
                # the variations that move the estimate exist in every era
                names |= {s for s, f in factors.items() if f != 1.0}
            for s in [""] + sorted(names):
                y, w = shapes.get(s, shapes[""])
                h = hist(proc + s, y, w)
                if carries_estimate:
                    f = factors.get(s, 1.0)
                    for k, (lv, lw) in enumerate(lowmass, start=1):
                        h.SetBinContent(k, h.GetBinContent(k) + f * lv)
                        h.SetBinError(
                            k, float(np.sqrt(h.GetBinError(k) ** 2 + f * f * lw))
                        )
                h.Write()
                h.Delete()


def _run_mass(args):
    card, era, cfg, input_dir, output_dir, saved, mass = args
    binning = Binning(card, era, cfg, input_dir, output_dir, saved)
    return binning.run_mass(mass), binning.member_fallbacks


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--input", required=True, help="merged histograms, <era>/<var>/<var>.root"
    )
    ap.add_argument("--output", required=True)
    ap.add_argument(
        "--era", required=True, help="the card's era (a group era is summed)"
    )
    ap.add_argument("--config", required=True, help="the datacard configuration")
    ap.add_argument(
        "--binning-config",
        help="the binning (n_bins, gates, control_region_bins, windows); optional with "
        "--edges, where its gates only warn",
    )
    ap.add_argument(
        "--edges",
        help="a binning.json this step wrote: apply its edges (of --era) instead of "
        "searching for them; every shape and uncertainty is still rebuilt in them",
    )
    ap.add_argument(
        "--masses",
        default="",
        help="comma-separated subset of the card's masses (tests)",
    )
    ap.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="masses processed in parallel, one process each (match the job's CPUs)",
    )
    args = ap.parse_args()

    if not args.binning_config and not args.edges:
        ap.error("--binning-config or --edges is required")
    binning_cfg, saved = None, None
    if args.binning_config:
        path = analysis_file(args.binning_config)
        binning_cfg = yaml.safe_load(open(path))
        check_binning_config(binning_cfg, path, edges=bool(args.edges))
    if args.edges:
        path = analysis_file(args.edges)
        saved = read_saved_edges(json.load(open(path)), args.era, path)
    card = Card(args.config, args.era)
    if args.masses:
        card.masses = [int(m) for m in args.masses.split(",")]
    binning = Binning(card, args.era, binning_cfg, args.input, args.output, saved)
    os.makedirs(args.output, exist_ok=True)
    binning.run(args.jobs)


if __name__ == "__main__":
    main()
