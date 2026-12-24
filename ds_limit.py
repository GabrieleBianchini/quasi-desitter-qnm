# -*- coding: utf-8 -*-
"""
Last revised 24/12/2026

@author: Gabriele Bianchini @ UniPD

Pure de Sitter limit (Sec. IV B of the paper), Lambda = 1.

1) Pure dS on (r_N, r_C), r_N = r_C/sqrt(2), with a Dirichlet wall at r_N.
   With z = H^2 r^2, H = sqrt(Lambda/3), the solution outgoing at r_C is
       chi ~ z^(l/2) (1-z)^(-i w/2H) 2F1(a, b; 1 - i w/H; 1 - z),
       a = (l - i w/H)/2,  b = (l + 3 - i w/H)/2,
   and the Dirichlet condition at z = 1/2 reads 2F1(a, b; 1 - i w/H; 1/2) = 0.
   The roots are found with mpmath and compared with the shooting method
   applied to the same problem (qds_tools.Shooter with dS=True).
2) Quasinormal frequencies of pure dS: -iH(l + 2n'), -iH(l + 3 + 2n').
3) (optional) The QdS spectrum followed from k0 = -0.9 to k0 = -0.66667
   with qds_tools.ShooterNC, written to ds_limit_tracking.csv.

Usage:  python ds_limit.py           parts 1 and 2 (a few seconds)
        python ds_limit.py track     also part 3 (about 30 minutes)
"""

import sys
import csv
import time
import numpy as np
import mpmath as mp
import qds_tools as Q

mp.mp.dps = 30
H = 1 / mp.sqrt(3)
YMAX = 2.6            # region Im(omega) >= -2.6, as in the paper


def wall_condition(w, ell):
    """2F1(a, b; 1 - i w/H; 1/2): zero at the modes of dS with a Dirichlet wall at r_N."""
    a = (ell - 1j * w / H) / 2
    b = (ell + 3 - 1j * w / H) / 2
    return mp.hyp2f1(a, b, 1 - 1j * w / H, mp.mpf(1) / 2)


def wall_modes(ell):
    """Shooting roots of the wall problem, then refined on the exact condition."""
    sh = Q.Shooter(-2 / 3, ell, dS=True)
    guesses = [-1j * y for y in Q.axis_roots(sh, 0.01, YMAX)]
    # complex roots: local minima of |DeltaL| on a grid, refined with the secant
    re = np.linspace(0.02, 3.0, 60); im = np.linspace(-YMAX, -0.02, 60)
    W = re[None, :] + 1j * im[:, None]
    A = np.abs(sh.DL(W.ravel())).reshape(W.shape)
    for i in range(1, len(im) - 1):
        for j in range(1, len(re) - 1):
            if A[i, j] == A[i - 1:i + 2, j - 1:j + 2].min():
                z, res = Q.complex_root(sh, W[i, j])
                if res < 1e-9 and z.real > 1e-6 and -YMAX <= z.imag < 0:
                    if all(abs(z - g) > 1e-6 for g in guesses):
                        guesses.append(z)
    out = []
    for g in sorted(guesses, key=lambda z: -z.imag):
        exact = complex(mp.findroot(lambda x: wall_condition(x, ell), mp.mpc(g)))
        out.append((g, exact))
    return out


def track_to_dS():
    """QdS spectrum (Im(omega) >= -4.6 kappa) from k0 = -0.9 to k0 = -0.66667."""
    k0s = -2 / 3 - np.logspace(np.log10(-2 / 3 + 0.9), np.log10(3.333e-6), 22)
    rows = []; zc = 0.223461 - 1.454071j; t0 = time.time()
    for k in k0s:
        for ell in range(4):
            sh = Q.ShooterNC(k, ell)
            for y in Q.axis_roots(sh, 0.01, 4.6 * sh.kap, n=260, mmax=12):
                rows.append((ell, k, 0.0, -y, sh.kap))
            if ell == 3:   # complex pair, followed from its value at k0 = -0.9
                z, res = Q.complex_root(sh, zc)
                if res < 1e-8 and z.real > 1e-3:
                    zc = z; rows.append((3, k, z.real, z.imag, sh.kap))
        print(f"k0 = {k:.7f} done, {time.time() - t0:.0f} s", flush=True)
    with open("ds_limit_tracking.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ell", "k0", "Re_omega", "Im_omega", "kappa"])
        w.writerows(rows)
    print("written ds_limit_tracking.csv")


if __name__ == "__main__":
    print("1) dS with a Dirichlet wall at r_N: shooting vs exact 2F1 root")
    for ell in range(4):
        for g, ex in wall_modes(ell):
            print(f"  l={ell}:  shooting {g.real:+.12f} {g.imag:+.12f}i   "
                  f"exact {ex.real:+.12f} {ex.imag:+.12f}i   |diff| = {abs(g - ex):.1e}")
    print(f"  l=0 in closed form: -i sqrt(Lambda/6) = {-np.sqrt(1 / 6):.12f} i")

    print("2) pure dS QNMs with Im(omega) >= -2.6")
    for ell in range(4):
        ys = sorted({float(H) * (ell + 2 * n) for n in range(10)} | {float(H) * (ell + 3 + 2 * n) for n in range(10)})
        print(f"  l={ell}: " + ", ".join(f"-{y:.6f}i" for y in ys if y <= YMAX))
    print("  (omega = 0 for l = 0 is excluded by the Dirichlet condition)")

    if len(sys.argv) > 1 and sys.argv[1] == "track":
        print("3) QdS spectrum toward k0* = -2/3")
        track_to_dS()
