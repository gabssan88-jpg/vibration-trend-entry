"""Vibration trend classification and onset estimation (make.fun program/v1).

Stdlib only. Reads every *.in in MAKEFUN_INPUT_DIR (default /input), writes
matching *.out in MAKEFUN_OUTPUT_DIR (default /output). Deterministic.
"""
import json
import math
import os
import statistics

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")


def median(xs):
    return statistics.median(xs)


def rolling_median(xs, w=5):
    n = len(xs)
    half = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(xs[lo:hi]))
    return out


def rolling_quantile(xs, w, q):
    n = len(xs)
    half = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(quantile(xs[lo:hi], q))
    return out


def active_split(t, v):
    """Split off low floor readings (inactive periods) via the largest
    log-gap in the lower half of sorted values. Returns (ta, va)."""
    n = len(v)
    s = sorted(v)
    med = s[n // 2]
    best_i, best_r = -1, 1.0
    for i in range(n - 1):
        if s[i] <= 0 or s[i + 1] <= 0:
            continue
        if i + 1 >= n // 2:
            break
        r = s[i + 1] / s[i]
        if r > best_r:
            best_r, best_i = r, i
    if best_i >= 0 and best_r > 2.0:
        thr = math.sqrt(s[best_i] * s[best_i + 1])
        pairs = [(tt, xx) for tt, xx in zip(t, v) if xx > thr]
    else:
        pairs = list(zip(t, v))
    pairs.sort()
    return [p[0] for p in pairs], [p[1] for p in pairs]


def quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def classify(t, v):
    ta, va = active_split(t, v)
    n = len(ta)
    if n < 15:
        return "insufficient_data", None
    span = ta[-1] - ta[0]
    if span < 14:
        return "insufficient_data", None
    # Upper-envelope smoother: rolling 75th percentile tracks the upper
    # operating level, so recurring low levels / floor residuals do not
    # fake a departure. (Median smoother flips between levels.)
    sa = rolling_quantile(va, 7, 0.75)
    cut = ta[0] + 0.25 * span
    base_idx = [i for i in range(n) if ta[i] <= cut]
    if len(base_idx) < 6:
        base_idx = list(range(min(6, n)))
    base = median([sa[i] for i in base_idx])
    bmad = sorted(abs(sa[i] - base) for i in base_idx)
    noise = 1.4826 * bmad[len(bmad) // 2]
    thr_global = base + max(3.0 * noise, 0.12 * base)
    cut40 = ta[0] + 0.40 * span
    ceil_idx = [i for i in range(n) if ta[i] <= cut40]
    ceil_early = quantile([sa[i] for i in ceil_idx], 0.90)
    # scan for the first decisive departure, judged against the LOCAL
    # pre-level (75th pct of the previous 20 smoothed readings).
    i0 = None
    thr_i = None
    for i in range(6, n):
        win = sa[max(0, i - 20):i]
        local = quantile(win, 0.75)
        thr = local + max(3.0 * noise, 0.08 * local)
        if sa[i] > thr:
            nxt = sa[i:i + 5]
            if sum(1 for x in nxt if x > thr) >= 3:
                if ta[i - 1] - ta[0] >= 10:
                    i0, thr_i = i, thr
                    break
    if i0 is None:
        # Fallback: a small persistent level shift (e.g. a +27% step) that
        # never clears the local departure threshold. Compare late level
        # with the early baseline, then locate the shift with short windows.
        late_cut0 = ta[-1] - 0.25 * span
        late0 = median([sa[i] for i in range(n) if ta[i] >= late_cut0])
        if late0 > base + max(3.0 * noise, 0.12 * base):
            for k in range(6, n - 4):
                pre5 = median(sa[k - 5:k])
                post5 = sa[k:k + 5]
                m5 = median(post5)
                thr5 = pre5 + max(3.0 * noise, 0.12 * pre5)
                if m5 > thr5 and sum(1 for x in post5 if x > thr5) >= 3:
                    if ta[k - 1] - ta[0] >= 10:
                        i0, thr_i = k, thr5
                        break
        if i0 is None:
            return "no_change", None
    onset = 0.5 * (ta[i0 - 1] + ta[i0])
    # rule C: departure only at the very end, 2-5 elevated readings, <7 days
    n_elev = sum(1 for j in range(i0, n) if sa[j] > thr_i)
    if 2 <= n_elev <= 5 and (ta[-1] - onset) < 7:
        return "insufficient_data", None
    if n_elev < 2:
        return "insufficient_data", None
    late_cut = ta[-1] - 0.25 * span
    late_idx = [i for i in range(n) if ta[i] >= late_cut]
    late = median([sa[i] for i in late_idx])
    peak = max(sa[i0:])
    if (late <= thr_global and peak > thr_global) or \
            (peak >= 1.4 * late and late <= 1.35 * ceil_early):
        return "spike_recovery", onset
    if late <= thr_global:
        return "no_change", None
    target = 0.90 * late
    t90 = None
    for j in range(i0, n):
        if sa[j] >= target:
            nxt = sa[j:j + 3]
            if len(nxt) >= 1 and sum(1 for x in nxt if x >= 0.85 * late) >= 1:
                t90 = ta[j]
                break
    if t90 is None:
        return "sustained_rise", onset
    if (t90 - onset) < 0.20 * span:
        return "step_stable", onset
    return "sustained_rise", onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.load(f)
        t = [float(x) for x in data["timestamps"]]
        v = [float(x) for x in data["values"]]
        label, onset = classify(t, v)
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
