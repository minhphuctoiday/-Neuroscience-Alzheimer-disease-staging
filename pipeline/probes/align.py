"""Slice alignment: which anatomical level does slice number i of a scan show?

The slice number is not an anatomical level: the 61 exported slices start at the skull base for one person and at the
ventricles for another. Each scan is therefore shifted, by a whole number of slices, to the position where its
thumbnails correlate best with a template, the mean thumbnail per level of the TRAIN patients (one scan each, aligned
one after the other to the mean of the others until nobody moves). Labels are never used. Validation and test scans
are aligned one by one to the finished template, so they cannot change it.

    level = slice number + shift          (shift = 0 for the median train patient)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pipeline.config import Cfg
from pipeline.preprocessing.brain import MEASURES

# the measures of one band: the mean over its slices of every relative measure, and the spread of three of them
_MEAN = [MEASURES.index(m) for m in MEASURES if m not in ("head_area", "brain_area")]
_SPREAD = [MEASURES.index(m) for m in ("tissue", "ventricles", "other_fluid")]


def band_feature_names(bands) -> list[str]:
    pairs = list(zip(bands[:-1], bands[1:]))
    return ([f"{MEASURES[j]}_mean_{a}_{b}" for a, b in pairs for j in _MEAN] +
            [f"{MEASURES[j]}_sd_{a}_{b}" for a, b in pairs for j in _SPREAD])


@dataclass
class Template:
    levels: np.ndarray           # (L,) consecutive slice levels
    mean: np.ndarray             # (L, D) unit-norm mean thumbnails, 0 where too few train patients were seen
    used: np.ndarray             # (L,) bool
    max_shift: int
    min_overlap: int

    def shift_of(self, scan: dict) -> tuple[int, float]:
        """(shift, mean correlation) of the best whole-slice shift; (0, nan) if no shift overlaps enough."""
        c = scan["T"] @ self.mean.T / np.sqrt(scan["T"].shape[1])            # thumbnails have norm sqrt(D) (or 0)
        n = np.arange(len(scan["slices"]))
        best = (0, float("nan"))
        for s in sorted(range(-self.max_shift, self.max_shift + 1), key=lambda v: (abs(v), v)):   # small shifts win ties
            pos = scan["slices"] + s - self.levels[0]
            ok = (pos >= 0) & (pos < len(self.levels))
            ok[ok] = self.used[pos[ok]]
            if ok.sum() < min(self.min_overlap, len(n)):
                continue
            r = float(c[n[ok], pos[ok]].mean())
            if np.isnan(best[1]) or r > best[1] + 1e-9:
                best = (s, r)
        return best


class _Sum:
    """Running sum of the aligned thumbnails per level, from which one scan can be taken out again."""

    def __init__(self, scans: list, shifts, levels, cfg_a: Cfg):
        self.levels, self.a = levels, cfg_a
        self.need = max(1, int(np.ceil(cfg_a.min_coverage * len(scans))))
        self.total = np.zeros((len(levels), scans[0]["T"].shape[1]), np.float32)
        self.count = np.zeros(len(levels), int)
        for scan, s in zip(scans, shifts):
            self._add(scan, s, 1)

    def _add(self, scan, s, sign: int):
        pos, ok = self._positions(scan, s)
        self.total[pos[ok]] += sign * scan["T"][ok]
        self.count[pos[ok]] += sign

    def _positions(self, scan, s):
        pos = scan["slices"] + s - self.levels[0]
        return pos, (pos >= 0) & (pos < len(self.levels))

    def template(self) -> Template:
        norm = np.linalg.norm(self.total, axis=1)
        used = (self.count >= self.need) & (norm > 1e-3)
        mean = np.where(used[:, None], self.total / np.maximum(norm, 1e-3)[:, None], 0).astype(np.float32)
        return Template(self.levels, mean, used, int(self.a.max_shift), int(self.a.min_overlap))

    def realign(self, scan: dict, s: int) -> tuple[int, float]:
        """Move one TRAIN scan from shift s to its best shift against the template of the OTHER train scans. With its
        own thumbnails in the template a scan would match itself at its current shift and never move."""
        self._add(scan, s, -1)
        new, r = self.template().shift_of(scan)
        self._add(scan, new, 1)
        return new, r


def one_scan_each(scans: list) -> list:
    """The first scan of every patient: people with more repeats must not weigh more."""
    first = {}
    for s in scans:
        first.setdefault(s["patient_id"], s)
    return list(first.values())


def fit_template(train_scans: list, cfg_a: Cfg, max_iter: int = 30) -> tuple[Template, dict]:
    scans = one_scan_each(train_scans)
    lo = min(int(s["slices"].min()) for s in scans) - int(cfg_a.max_shift)
    hi = max(int(s["slices"].max()) for s in scans) + int(cfg_a.max_shift)
    levels = np.arange(lo, hi + 1)
    shifts = np.zeros(len(scans), int)
    seen = {shifts.tobytes()}
    for it in range(1, max_iter + 1):
        # one scan after the other, each against the template as it stands: moving all at once makes neighbours swap
        # places for ever
        total, new, found = _Sum(scans, shifts, levels, cfg_a), shifts.copy(), []
        for i, scan in enumerate(scans):
            new[i], r = total.realign(scan, int(shifts[i]))
            found.append(r)
        new = np.clip(new - int(np.median(new)), -int(cfg_a.max_shift), int(cfg_a.max_shift))
        moves = np.abs(new - shifts)
        shifts = new
        if shifts.tobytes() in seen:         # nobody moved, or a few scans swing between two neighbouring slices
            break
        seen.add(shifts.tobytes())
    template = _Sum(scans, shifts, levels, cfg_a).template()
    return template, {"iterations": it, "converged": bool(moves.max() <= 1 and (moves > 0).mean() <= 0.05),
                      "still_swinging": int((moves > 0).sum()), "train_patients": len(scans),
                      "mean_correlation": float(np.nanmean(found)),
                      "shift_sd": float(shifts.std()), "shift_min": int(shifts.min()), "shift_max": int(shifts.max())}


def scan_shifts(scans: list, template: Template | None) -> np.ndarray:
    return np.array([0 if template is None else template.shift_of(s)[0] for s in scans], int)


def band_features(scans: list, shifts, bands) -> tuple[list, np.ndarray, np.ndarray]:
    """(patient_ids, X (patients, features), label_idx): band statistics per scan, averaged over a patient's scans.
    A band the scans of a patient do not reach is NaN (filled with the TRAIN median by the probe)."""
    edges = list(zip(bands[:-1], bands[1:]))
    per_patient, label = {}, {}
    for scan, s in zip(scans, shifts):
        level = scan["slices"] + s
        means, spreads = [], []
        for a, b in edges:
            m = scan["M"][(level >= a) & (level < b)]
            m = m[np.isfinite(m[:, _MEAN[0]])]                        # slices without a measurable brain
            means.append(m[:, _MEAN].mean(0) if len(m) else np.full(len(_MEAN), np.nan))
            spreads.append(m[:, _SPREAD].std(0) if len(m) else np.full(len(_SPREAD), np.nan))
        per_patient.setdefault(scan["patient_id"], []).append(np.concatenate(means + spreads))
        label[scan["patient_id"]] = scan["label_idx"]
    ids = sorted(per_patient)
    X = []
    for pid in ids:
        rows = np.stack(per_patient[pid])
        seen = np.isfinite(rows)
        n = seen.sum(0)
        X.append(np.where(n > 0, np.where(seen, rows, 0).sum(0) / np.maximum(n, 1), np.nan))
    return ids, np.stack(X), np.array([label[p] for p in ids])
