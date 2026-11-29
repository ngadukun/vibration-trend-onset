"""Vibration trend classification and onset estimation.

Reads each case (a UTF-8 JSON line holding "timestamps" and "values") from
MAKEFUN_INPUT_DIR (default /input) and writes one JSON line per case to
MAKEFUN_OUTPUT_DIR (default /output): {"label": ..., "onset_time": ...}.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Pure Python 3.13 standard library, deterministic.

Method, in brief: work in log10 space (amplitudes are positive and the
noise is multiplicative).  Split off the low inactive "floor" readings at
the first wide gap in the sorted log-values.  Apply the brief's
insufficient-data rules A and B on the active readings.  Mark isolated
glitches with a median filter, then look for the dominant upward change
point with a CUSUM-style split search on winsorized log-values.  Shape
tests separate a spike (peak, then recovery toward the old baseline) from
a step (flat new plateau) and a sustained rise (level still growing in
the last third).  Brief excursions that start at their peak and decay
(restart transients) are masked and the search repeats.  A change is only
confirmed with the brief's support: >=6 active readings spanning >=10
days strictly before onset and >=7 spanning >=14 days at/after it;
an unconfirmable departure confined to the last 2-5 active readings is
rule C (insufficient_data).
"""

import json
import math
import os

CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")

FLOOR_GAP = 0.15        # dex: min sorted-log gap that can separate floor readings
STEP_MIN = 0.062        # dex: min level shift that counts as a real change
Z_MIN = 5.0             # min split statistic for a change point
GLITCH_DEV = 0.55       # dex from the local median that marks a glitch
TAIL_FRAC = 0.45        # recovery level as a share of the peak elevation


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def rolling_median(xs, w=5):
    """Centred rolling median, window w (odd), edges shrunk.
    Sliding sorted window: O(n * w), safe for 30000-reading cases."""
    import bisect
    n = len(xs)
    h = w // 2
    win = []
    out = [0.0] * n
    right = -1
    for i in range(n):
        want_r = i + h
        if want_r > n - 1:
            want_r = n - 1
        while right < want_r:
            right += 1
            bisect.insort(win, xs[right])
        drop = i - h - 1
        if drop >= 0:
            del win[bisect.bisect_left(win, xs[drop])]
        m = len(win)
        mid = m // 2
        if m % 2:
            out[i] = win[mid]
        else:
            out[i] = 0.5 * (win[mid - 1] + win[mid])
    return out


def split_floor(ts, xs):
    """Split log-values xs into (active_idx, floor_idx).  Candidate gaps
    are the wide gaps low in the sorted values (inactive floor readings
    sit far below the active level, but stray low readings can bridge
    the gap, so take the lowest candidate that is at least 0.6x the
    widest candidate).  A low group that sits entirely before the high
    group in time, with both groups well populated and long-spanning,
    is a genuine earlier regime, not floor."""
    n = len(xs)
    order = sorted(range(n), key=lambda i: xs[i])
    sx = [xs[i] for i in order]
    limit = int(0.90 * n)
    cand = []
    for i in range(1, n - 3):
        if i > limit:
            break
        gap = sx[i + 1] - sx[i]
        if gap >= FLOOR_GAP and i + 1 >= 2:
            cand.append((i, gap))
    if not cand:
        return list(range(n)), []
    widest = max(g for _i, g in cand)
    cut = None
    for i, gap in cand:
        if gap >= 0.6 * widest:
            cut = 0.5 * (sx[i] + sx[i + 1])
            break
    if cut is None:
        return list(range(n)), []
    low = [i for i in range(n) if xs[i] <= cut]
    high = [i for i in range(n) if xs[i] > cut]
    if low and high:
        lt = [ts[i] for i in low]
        ht = [ts[i] for i in high]
        if (max(lt) < min(ht) and len(low) >= 15 and len(high) >= 15
                and max(lt) - min(lt) >= 14.0 and max(ht) - min(ht) >= 14.0):
            return list(range(n)), []
        # Wrapped low group: low readings on both sides of one solid
        # high block, at a modest ratio, are a baseline with a spike,
        # not a floor: the high block is the excursion, both groups are
        # active.  (A floor far below the block keeps the split.)
        if (min(lt) < min(ht) and max(lt) > max(ht) and len(low) >= 15
                and max(lt) - min(lt) >= 14.0
                and median([xs[i] for i in high])
                - median([xs[i] for i in low]) < 0.55):
            highset = set(high)
            idxs = [i for i in range(n) if i in highset]
            if idxs and len(idxs) >= 0.9 * (idxs[-1] - idxs[0] + 1):
                return list(range(n)), []
    return high, low


def mark_glitches(xs):
    """Indices whose value sits far from the centred 5-reading median."""
    if len(xs) < 5:
        return set()
    rm = rolling_median(xs, 5)
    return {i for i in range(len(xs)) if abs(xs[i] - rm[i]) > GLITCH_DEV}


def best_up_split(xs):
    """Best single upward mean shift: returns (k, delta, z) with the post
    segment xs[k:], or None.  Winsorized prefix-sum scan, O(n)."""
    n = len(xs)
    if n < 12:
        return None
    sx = sorted(xs)
    lo = sx[max(0, int(0.05 * n))]
    hi = sx[min(n - 1, int(0.95 * n) + 1)]
    w = [min(max(v, lo), hi) for v in xs]
    s1 = [0.0] * (n + 1)
    s2 = [0.0] * (n + 1)
    for i, v in enumerate(w):
        s1[i + 1] = s1[i] + v
        s2[i + 1] = s2[i] + v * v
    best = None
    for k in range(5, n - 4):
        m1 = s1[k] / k
        m2 = (s1[n] - s1[k]) / (n - k)
        if m2 <= m1:
            continue
        ss = s2[n] - s1[n] * s1[n] / n
        var = ss / (n - 1) if n > 1 else 0.0
        if var <= 1e-12:
            z = 99.0
        else:
            z = (m2 - m1) / math.sqrt(var * (1.0 / k + 1.0 / (n - k)))
        if best is None or z > best[2]:
            best = (k, m2 - m1, z)
    return best


def walk_back_onset(ts, rm, start, threshold):
    """From index `start` (inside the changed region) walk back while the
    rolling median stays above `threshold`; two consecutive readings at or
    below it end the walk.  Returns the first changed index."""
    i = start
    below = 0
    while i > 0:
        if rm[i - 1] <= threshold:
            below += 1
            if below >= 2:
                break
        else:
            below = 0
        i -= 1
    return i


def forward_onset(tt, xx, rm, base, target, frac, upto, sustained):
    """First index i <= upto whose forward window (next W readings) has
    median at least base + frac*(target - base).  When `sustained`, the
    rolling median must then stay above base + 0.10*(target - base)
    (one dip allowed).  Returns an index or None."""
    n = len(xx)
    w = min(25, max(5, n // 16))
    thr = base + frac * (target - base)
    floor_rm = base + 0.10 * (target - base)
    dips = None
    if sustained:
        dips = [0] * (n + 1)
        for j in range(n):
            dips[j + 1] = dips[j] + (1 if rm[j] < floor_rm else 0)
    for i in range(0, min(upto, n - 1) + 1):
        win = xx[i:i + w]
        if len(win) < 3:
            break
        if median(win) < thr:
            continue
        if sustained and dips[n] - dips[i] > 1:
            continue
        return i
    return None


def onset_time_at(tt, i):
    """Onset time for a departure first seen at index i: the midpoint
    between the previous reading and it (its own time when i == 0)."""
    if i <= 0:
        return tt[0]
    return 0.5 * (tt[i - 1] + tt[i])


def support(ts_a, onset_t):
    """(pre_count, pre_span, post_count, post_span) of active readings
    around onset_t: strictly before vs at/after."""
    pre = [t for t in ts_a if t < onset_t]
    post = [t for t in ts_a if t >= onset_t]
    def span(g):
        return (g[-1] - g[0]) if len(g) >= 2 else 0.0
    return len(pre), span(pre), len(post), span(post)


def confirmed(ts_a, onset_t):
    pc, ps, qc, qs = support(ts_a, onset_t)
    return pc >= 6 and ps >= 10.0 and qc >= 7 and qs >= 14.0


def spike_scan(tc, xc, ts_a):
    """Fallback spike hunt on the rolling-median curve: a bounded
    excursion well above the head baseline, with recovery after it.
    The single-split search can miss this because its post segment
    dilutes the excursion with the recovery readings.  Returns
    (label, onset) or None."""
    n = len(xc)
    if n < 15:
        return None
    rm = rolling_median(xc, 5)
    head_n = max(8, n // 4)
    base = median(xc[:head_n])
    p = max(range(n), key=lambda i: rm[i])
    peak = rm[p]
    if peak - base < 0.13:
        return None
    thr = base + 0.35 * (peak - base)
    s = p
    while s > 0 and rm[s - 1] > thr:
        s -= 1
    e = p
    while e < n - 1 and rm[e + 1] > thr:
        e += 1
    if e >= n - 3:
        return None  # runs to the end: a step or a rise, not a spike
    after = xc[e + 1:]
    if len(after) < 3 or median(after) > base + TAIL_FRAC * (peak - base):
        return None
    exc = xc[s:e + 1]
    strong = sum(1 for v in exc if v >= base + 0.6 * (peak - base))
    if strong < 3 or tc[e] - tc[s] < 1.0:
        return None
    pk_at = exc.index(max(exc))
    h = max(1, len(exc) // 2)
    if len(exc) <= 8 and pk_at <= 1 and \
            median(exc[h:]) < median(exc[:h]) - 0.06:
        return None  # restart transient shape
    onset_t = onset_time_at(tc, s)
    if confirmed(ts_a, onset_t):
        return "spike_recovery", onset_t
    return None


def classify(ts, vs):
    n_all = len(ts)
    xs_all = [math.log10(v) for v in vs]
    act, _floor = split_floor(ts, xs_all)
    if len(act) < 15:
        return "insufficient_data", None
    ta = [ts[i] for i in act]
    xa = [xs_all[i] for i in act]
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    gl = mark_glitches(xa)
    keep = [i for i in range(len(ta)) if i not in gl]
    tc = [ta[i] for i in keep]
    xc = [xa[i] for i in keep]
    if len(tc) < 12:
        return "no_change", None

    masked = [False] * len(tc)
    unconfirmed_end = False
    found_departure = False
    for _attempt in range(3):
        idx = [i for i in range(len(tc)) if not masked[i]]
        if len(idx) < 12:
            break
        tt = [tc[i] for i in idx]
        xx = [xc[i] for i in idx]
        sp = best_up_split(xx)
        if sp is None or sp[1] < STEP_MIN or sp[2] < Z_MIN:
            break
        k = sp[0]
        pre = xx[:k]
        post = xx[k:]
        l1 = median(pre)
        l2 = median(post)
        if l2 - l1 < STEP_MIN:
            break
        rm = rolling_median(xx, 5)
        peak = max(rm[k:])
        tail_n = max(5, int(0.25 * len(xx)))
        l3 = median(xx[len(xx) - tail_n:])
        head_n = max(8, len(xx) // 4)
        base = median(xx[:head_n])
        if peak - l1 >= STEP_MIN and l3 <= l1 + TAIL_FRAC * (peak - l1):
            # Spike candidate: locate the excursion [start, end).
            start = forward_onset(tt, xx, rm, base, peak, 0.35,
                                  min(len(xx) - 1, k + max(3, len(xx) // 16)),
                                  False)
            if start is None:
                start = walk_back_onset(tt, rm, k, base + 0.4 * (peak - base))
            end = len(xx)
            for j in range(k, len(xx)):
                if rm[j] <= l1 + 0.35 * (peak - l1):
                    end = j
                    break
            exc = xx[start:end]
            if exc:
                pk = max(exc)
                pk_at = exc.index(pk)
                h = max(1, len(exc) // 2)
                decays = median(exc[h:]) < median(exc[:h]) - 0.06
                if len(exc) <= 8 and pk_at <= 1 and decays:
                    # Restart transient: mask it and search again.
                    for j in range(start, end):
                        masked[idx[j]] = True
                    continue
            onset_t = onset_time_at(tt, start)
            found_departure = True
            if confirmed(ta, onset_t):
                return "spike_recovery", onset_t
            unconfirmed_end = end >= len(xx) - 1
            break
        # Step or sustained rise.
        start = forward_onset(tt, xx, rm, base, l3, 0.25, k, True)
        if start is None:
            start = walk_back_onset(tt, rm, k, 0.5 * (l1 + l2))
        onset_t = onset_time_at(tt, start)
        third = max(1, len(post) // 3)
        g1 = median(post[:third])
        g2 = median(post[third:2 * third])
        g3 = median(post[2 * third:])
        if g3 - g2 >= 0.025 and g2 - g1 >= 0.0 and g3 - g1 >= 0.07:
            label = "sustained_rise"
        else:
            label = "step_stable"
        if label == "sustained_rise":
            # Refine the onset: walk back from deep inside the rise to
            # where the rolling median last sat at the baseline level.
            head = xx[:head_n]
            mad = median([abs(v - base) for v in head]) * 1.4826
            thr_r = base + max(0.045, 1.2 * mad)
            deep = None
            for j in range(len(xx)):
                if rm[j] >= base + 0.5 * (l3 - base):
                    deep = j
                    break
            if deep is not None:
                start = walk_back_onset(tt, rm, deep, thr_r)
                onset_t = onset_time_at(tt, start)
        found_departure = True
        if confirmed(ta, onset_t):
            return label, onset_t
        unconfirmed_end = start >= len(xx) - 6
        break

    if not found_departure:
        found = spike_scan(tc, xc, ta)
        if found is not None:
            return found

    # Rule C: an unconfirmable upward departure confined to the very end.
    base = median(xc[:max(6, int(0.7 * len(xc)))])
    m = 0
    for v in reversed(xc):
        if v >= base + STEP_MIN:
            m += 1
        else:
            break
    if 2 <= m <= 5:
        first_elev_t = tc[len(tc) - m]
        pre_ts = [t for t in ta if t < first_elev_t]
        if pre_ts:
            mid = 0.5 * (pre_ts[-1] + first_elev_t)
            earlier_high = max(rolling_median(xc[:len(xc) - m], 5)) \
                if len(xc) - m >= 5 else base
            tail_level = median(xc[len(xc) - m:])
            if ta[-1] - mid < 7.0 and tail_level > earlier_high + 0.03:
                return "insufficient_data", None
    if unconfirmed_end:
        return "insufficient_data", None
    return "no_change", None


def run_case(path):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.loads(fh.read())
    ts = [float(t) for t in data["timestamps"]]
    vs = [float(v) for v in data["values"]]
    label, onset = classify(ts, vs)
    if label in CHANGE_LABELS:
        onset = round(float(onset), 4)
        onset = min(max(onset, ts[0]), ts[-1])
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            answer = run_case(os.path.join(in_dir, name))
        except Exception:
            answer = {"label": "no_change", "onset_time": None}
        out_path = os.path.join(out_dir, stem + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(answer) + "\n")


if __name__ == "__main__":
    main()
