"""
Robust clock alignment from event timestamps.

Works directly on event times (rising edges), not on a synthetic binary
signal. Handles: missing events on either side, timing jitter, unknown
offset, and clock drift (linear or slowly varying).

Model:  t_ref ≈ a * t_sig + b        (optionally + smooth residual correction)

Steps
1. Coarse offset: match the *pattern* of inter-event intervals in the
   preamble (non-uniform spacing makes it unique) by counting coincidences
   over a grid of candidate offsets.
2. Progressive matching: pair each ref event with its nearest sig event
   (unambiguous while the error < half a frame period), robustly fit a line
   on the pairs, then extend the time window (doubling) so drift never
   accumulates past the matching tolerance.
3. Final robust fit on all pairs (iteratively reweighted / MAD trimming).
   Optionally fit the lower envelope of latency instead of the median.
"""
import numpy as np


def rising_edges(t, x):
    """Event times from your interleaved 1/0 arrays (or pass events directly)."""
    t = np.asarray(t);
    x = np.asarray(x)
    return t[x == 1]


def _match_nearest(ev_ref, ev_sig_mapped, tol):
    """For every ref event, the index of the nearest mapped sig event, if within tol."""
    idx = np.searchsorted(ev_sig_mapped, ev_ref)
    idx = np.clip(idx, 1, len(ev_sig_mapped) - 1)
    left = ev_sig_mapped[idx - 1];
    right = ev_sig_mapped[idx]
    use_left = (ev_ref - left) < (right - ev_ref)
    j = np.where(use_left, idx - 1, idx)
    d = ev_ref - ev_sig_mapped[j]
    ok = np.abs(d) < tol
    i = np.nonzero(ok)[0]
    j = j[ok]
    # enforce one-to-one: if two ref events hit the same sig event keep the closer
    order = np.lexsort((np.abs(d[ok]), j))
    i, j = i[order], j[order]
    first = np.r_[True, j[1:] != j[:-1]]
    i, j = i[first], j[first]
    srt = np.argsort(i)
    return i[srt], j[srt]


def _robust_line(x, y, n_iter=5, k=3.0):
    """Line fit with iterative MAD trimming. Returns a, b, inlier mask."""
    m = np.ones_like(x, bool)
    for _ in range(n_iter):
        a, b = np.polyfit(x[m], y[m], 1)
        r = y - (a * x + b)
        mad = 1.4826 * np.median(np.abs(r[m] - np.median(r[m]))) + 1e-12
        m_new = np.abs(r - np.median(r[m])) < k * mad
        if m_new.sum() < 3 or np.array_equal(m_new, m):
            m = m_new if m_new.sum() >= 3 else m
            break
        m = m_new
    a, b = np.polyfit(x[m], y[m], 1)
    return a, b, m


def coarse_offset(ev_ref, ev_sig, search=(-0.5, 0.5), step=2e-4, tol=1.5e-3,
                  window=3.0):
    """
    Find offset b (t_ref ≈ t_sig + b) by maximizing the number of coincident
    events within the first `window` seconds (the preamble). Inputs should
    already be roughly zeroed (e.g. minus each one's first event time).
    """
    r = ev_ref[ev_ref < ev_ref[0] + window + search[1]]
    s = ev_sig[ev_sig < ev_sig[0] + window]
    offsets = np.arange(search[0], search[1] + step, step)
    counts = np.empty(len(offsets), int)
    for k, b in enumerate(offsets):
        sm = s + b
        idx = np.clip(np.searchsorted(sm, r), 1, len(sm) - 1)
        d = np.minimum(np.abs(r - sm[idx - 1]), np.abs(r - sm[idx]))
        counts[k] = np.sum(d < tol)
    best = offsets[np.argmax(counts)]
    # refine: median of the residuals at the best offset
    sm = s + best
    i, j = _match_nearest(r, sm, tol)
    best += np.median(r[i] - sm[j])
    return best, counts.max() / len(r), (offsets, counts)


def fit_clock_mapping(ev_ref, ev_sig, period=0.010, search=(-0.5, 0.5),
                      preamble_window=3.0, envelope=False, verbose=False):
    """
    ev_ref, ev_sig : event times (seconds) on reference (PC) and signal (camera) clocks.
    Returns dict with a, b (t_ref = a*t_sig + b, in the ORIGINAL time bases),
    matched index pairs, residuals and quality metrics.
    """
    ev_ref = np.sort(np.asarray(ev_ref, float))
    ev_sig = np.sort(np.asarray(ev_sig, float))
    r0, s0 = ev_ref[0], ev_sig[0]
    R, S = ev_ref - r0, ev_sig - s0  # work in zeroed coordinates

    tol = 0.45 * period  # matching tolerance (< half period)

    # 1) coarse offset from preamble pattern
    b, frac, _ = coarse_offset(R, S, search=search, tol=0.15 * period,
                               window=preamble_window)
    a = 1.0
    if verbose:
        print(f"coarse offset {b * 1e3:.3f} ms, preamble coincidence {frac:.1%}")

    # 2) progressive window growth
    T = max(preamble_window, 4 * period)
    t_end = S[-1]
    while True:
        Sm = a * S + b
        Rw = R[R < a * min(T, t_end) + b]
        i, j = _match_nearest(Rw, Sm, tol)
        a, b, _ = _robust_line(S[j], Rw[i])
        if verbose:
            print(f"window {T:9.1f}s  pairs {len(i):7d}  a-1 = {(a - 1) * 1e6:8.3f} ppm")
        if T >= t_end:
            break
        T *= 2

    # 3) final match on everything + robust fit
    i, j = _match_nearest(R, a * S + b, tol)
    a, b, inl = _robust_line(S[j], R[i])
    res = R[i] - (a * S[j] + b)

    if envelope:
        # PC receive time = capture time + positive latency. Use the lower
        # envelope (e.g. 5th pct in time bins) to estimate min latency line.
        nb = 50
        edges = np.linspace(S[j].min(), S[j].max(), nb + 1)
        bi = np.clip(np.digitize(S[j], edges) - 1, 0, nb - 1)
        xs, ys = [], []
        for k in range(nb):
            m = (bi == k) & inl
            if m.sum() > 20:
                q = np.percentile(res[m], 5)
                xs.append(np.median(S[j][m]));
                ys.append(q)
        da, db = np.polyfit(xs, ys, 1)
        a += da;
        b += db
        res = R[i] - (a * S[j] + b)

    # convert back to original time bases: t_ref = A*t_sig + B
    A = a
    B = r0 + b - a * s0
    out = dict(
        a=A, b=B, drift_ppm=(A - 1) * 1e6,
        ref_idx=i, sig_idx=j, residuals=res,
        frac_ref_matched=len(i) / len(R),
        frac_sig_matched=len(j) / len(S),
        frac_inliers=inl.mean(),
        resid_std=np.std(res[inl]),
        resid_mad=1.4826 * np.median(np.abs(res - np.median(res))),
    )
    return out


def map_sig_to_ref(t_sig, fit):
    return fit["a"] * np.asarray(t_sig) + fit["b"]


def residual_drift_check(fit, ev_sig, nbins=30):
    """Median residual in time bins — reveals non-linear drift if any."""
    S = ev_sig[fit["sig_idx"]]
    res = fit["residuals"]
    edges = np.linspace(S.min(), S.max(), nbins + 1)
    bi = np.clip(np.digitize(S, edges) - 1, 0, nbins - 1)
    med = np.array([np.median(res[bi == k]) if np.any(bi == k) else np.nan
                    for k in range(nbins)])
    return 0.5 * (edges[1:] + edges[:-1]), med
