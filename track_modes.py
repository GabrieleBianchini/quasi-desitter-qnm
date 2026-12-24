# -*- coding: utf-8 -*-
"""
Last revised 24/12/2026

@author: Gabriele Bianchini @ UniPD

Mode tracking in k0 (Fig. 3 of the paper).

Each mode is labeled by its n at k0 = -5/3 and followed in both directions,
using the frequencies at the previous values of k0 (linear extrapolation) as
the starting point, without reordering the modes by Im(omega). On the imaginary
axis the roots are found as sign changes of DeltaL near the prediction. When two
axis modes are lost together and were close to each other, they have coalesced:
the two members of the pair are then searched separately, starting from small
real parts of opposite sign, and followed with a complex secant iteration.

Usage:  python track_modes.py 3        (or 0,1  or 0,1,2,3)
Output: tracking_l<ells>.csv with columns ell, n, k0, Re_omega, Im_omega, how.
Runtime: about 15 minutes per multipole on a laptop.
"""

import sys
import csv
import time
import numpy as np
import qds_tools as Q

ELLS = [int(a) for a in (sys.argv[1] if len(sys.argv) > 1 else "3").split(",")]

# exceptional point for ell = 3 (Sec. IV A of the paper)
KC = -0.98441177

# k0 sampling: step 0.05 in [-10,-0.9], 0.005 in [-1.2,-0.9], 1e-4 in [-0.9864,-0.9824],
# plus a few points around KC
grid = (set(np.round(np.arange(-10, -0.9 + 1e-9, 0.05), 6))
        | set(np.round(np.arange(-1.2, -0.9 + 1e-9, 0.005), 6))
        | set(np.round(np.arange(-0.9864, -0.9824 + 1e-12, 1e-4), 6))
        | {round(KC + d, 9) for d in (-1e-5, -3e-6, -1e-6, 1e-6, 3e-6, 1e-5)}
        | {-5 / 3})
grid = np.array(sorted(grid))
i0 = int(np.argmin(abs(grid + 5 / 3)))

# n = 0, 1, 2 at k0 = -5/3 (Tables I-IV), as y with omega = -i y
START = {0: [0.907062, 2.239025, 3.412939], 1: [0.965989, 2.256439, 3.417621],
         2: [1.089545, 2.288046, 3.425286], 3: [1.293673, 2.323001, 3.432234]}

kap = lambda k: np.sqrt((-1 - 3 * k) / 3)
rows = []


def track(ell, order):
    st = {n: dict(hist=[(grid[i0], -1j * y)], mode='axis') for n, y in enumerate(START[ell])}
    kprev = grid[i0]
    for idx in order:
        k = grid[idx]; sh = Q.Shooter(k, ell)
        dk = abs(kap(k) - kap(kprev)); kprev = k
        # prediction from the last two points
        pred = {}
        for n, s in st.items():
            h = s['hist']
            if len(h) >= 2 and h[-1][0] != h[-2][0]:
                (k1, w1), (k2, w2) = h[-2], h[-1]
                pred[n] = w2 + (w2 - w1) * (k - k2) / (k2 - k1)
            else:
                pred[n] = h[-1][1]
            if s['mode'] == 'axis':
                pred[n] = complex(0, pred[n].imag)
        # axis modes: roots near the prediction, wider window if none is found
        axis_n = [n for n in st if st[n]['mode'] == 'axis']
        cand = {}
        for n in axis_n:
            y = -pred[n].imag
            hw = max(0.005, 4 * abs(pred[n] - st[n]['hist'][-1][1]), 3 * (n + 1) * dk)
            c = Q.axis_roots(sh, max(1e-3, y - hw), y + hw, n=40)
            if not c:
                c = Q.axis_roots(sh, max(1e-3, y - 5 * hw), y + 5 * hw, n=200)
            cand[n] = c
        used = set(); lost = []
        for n in sorted(axis_n, key=lambda n: min([abs(r + pred[n].imag) for r in cand[n]] or [9])):
            opts = [r for r in cand[n] if round(r, 10) not in used]
            if not opts:
                lost.append(n); continue
            r = min(opts, key=lambda r: abs(r + pred[n].imag)); used.add(round(r, 10))
            st[n]['hist'].append((k, -1j * r)); rows.append((ell, n, k, 0.0, -r, 'axis'))
        # two close axis modes lost together: coalescence, search the pair off the axis
        if len(lost) == 2 and abs(pred[lost[0]].imag - pred[lost[1]].imag) < 0.2:
            for j, n in enumerate(sorted(lost)):
                sgn = +1 if j == 0 else -1
                z, res = Q.complex_root(sh, complex(sgn * 0.01, pred[n].imag))
                if abs(z.real) < 1e-8:
                    z = complex(0, z.imag)
                else:
                    st[n]['mode'] = 'complex'
                st[n]['hist'].append((k, z))
                rows.append((ell, n, k, z.real, z.imag, 'complex' if z.real else 'axis'))
        else:
            for n in lost:
                y = -pred[n].imag
                c = Q.axis_roots(sh, max(1e-3, y - 0.2), y + 0.2, n=800)
                c = [r for r in c if round(r, 10) not in used]
                if c:
                    r = min(c, key=lambda r: abs(r - y)); used.add(round(r, 10))
                    st[n]['hist'].append((k, -1j * r)); rows.append((ell, n, k, 0.0, -r, 'axis'))
                else:
                    rows.append((ell, n, k, np.nan, np.nan, 'LOST'))
        # complex modes: secant from the prediction
        for n in [n for n in st if st[n]['mode'] == 'complex' and st[n]['hist'][-1][0] != k]:
            z, res = Q.complex_root(sh, pred[n])
            st[n]['hist'].append((k, z)); rows.append((ell, n, k, z.real, z.imag, 'complex'))


if __name__ == "__main__":
    t0 = time.time()
    for ell in ELLS:
        track(ell, range(i0, len(grid)))          # toward k0 = -0.9
        track(ell, range(i0 - 1, -1, -1))         # toward k0 = -10
        print(f"ell={ell} done, {time.time() - t0:.0f} s", flush=True)
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    name = "tracking_l" + "".join(map(str, ELLS)) + ".csv"
    with open(name, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ell", "n", "k0", "Re_omega", "Im_omega", "how"])
        w.writerows(rows)
    print("written", name)

    # where the pair appears: last k0 with the two modes on the axis, first k0 off the axis
    for ell in ELLS:
        cx = sorted(r[2] for r in rows if r[0] == ell and r[1] == 0 and r[5] == 'complex')
        if cx:
            ax = [r[2] for r in rows if r[0] == ell and r[1] == 0 and r[5] == 'axis' and r[2] < cx[0]]
            print(f"ell={ell}: coalescence between k0 = {max(ax):.8f} and k0 = {cx[0]:.8f}")
