"""Target-speed dips in a demo4 trace: how often, how periodic, and what P(stop) does around them."""
import sys, numpy as np
t = np.load(sys.argv[1])
n, v, tgt, raw, pstop, thr, brk, steer = t.T
moving = v > 3.0
dip = moving & (tgt < 0.5)                      # post-processed target zeroed while driving
print(f"steps {len(t)}, moving {moving.sum()}, zeroed-target-while-moving {dip.sum()} ({dip.sum() / max(moving.sum(), 1):.0%})")
print(f"P(stop) while moving: median {np.nanmedian(pstop[moving]):.2f}, p90 {np.nanpercentile(pstop[moving], 90):.2f}; "
      f"at dips: median {np.nanmedian(pstop[dip]) if dip.any() else float('nan'):.2f}")
on = np.flatnonzero(dip[1:] & ~dip[:-1]) + 1       # dip onsets
if len(on) > 2:
    gaps = np.diff(n[on])
    print("gaps between dip onsets (steps):", np.bincount(gaps.astype(int))[:30].nonzero()[0].tolist()[:20],
          "| median", np.median(gaps), "| hist", dict(zip(*np.unique(gaps.astype(int), return_counts=True))))
    lens = [np.argmax(~dip[o:]) for o in on]
    print("dip lengths (steps):", dict(zip(*np.unique(lens, return_counts=True))))
    print("brake at dips:", np.round(brk[dip].mean(), 2), "throttle at dips:", np.round(thr[dip].mean(), 2))
    # phase vs step parity / mod 10, to catch sensor-cycle aliasing
    for m in (2, 4, 5, 10):
        print(f"dip onset step mod {m}:", np.bincount((n[on] % m).astype(int), minlength=m).tolist())
