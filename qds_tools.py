# -*- coding: utf-8 -*-
"""
Last revised 24/12/2026

@author: Gabriele Bianchini @ UniPD

Vectorised port of qnm_shooting.py, used for the mode tracking in k0 and for
the pure de Sitter limit (track_modes.py, ds_limit.py).

Same equations, same Frobenius series at r_N (branch s = 3/2) and at r_C
(outgoing, truncated at order M), same RK4 integrator and same matching
criterion DeltaL = L_in - L_out as qnm_shooting.py. The arithmetic is float64,
which has the same precision as mp.mp.dps = 15 in qnm_shooting.py; using numpy
arrays, DeltaL is evaluated on many trial frequencies at once.

Lambda = 1 throughout, so k0 here is k0/Lambda in the paper.
"""

import numpy as np
from scipy.optimize import brentq

Lam = 1.0
RN = np.sqrt(1.5 / Lam)      # singularity r_N
RC = np.sqrt(3 / Lam)        # cosmological horizon r_C


def coef(r, k0, ell):
    """Coefficients of R'' = -(a R' + (omega^2 b + c) R) for the QdS metric."""
    f = 1 - Lam * r**2 / 3; Nf = 1 - 2 * Lam * r**2 / 3; D = 1 + k0 * r**2; h = f * D / Nf
    fp = -2 * Lam * r / 3; Dp = 2 * k0 * r; Np = -4 * Lam * r / 3
    hp = ((fp * D + f * Dp) * Nf - f * D * Np) / Nf**2
    ppp = (fp * h + f * hp) / 2
    P2 = h; P1 = ppp / f; Q = -ell * (ell + 1) / r**2 - ppp / (f * r)
    return P1 / P2, 1 / (f * P2), Q / P2


def coef_dS(r, ell):
    """Same coefficients for pure dS (g = f)."""
    f = 1 - Lam * r**2 / 3; fp = -2 * Lam * r / 3; ppp = f * fp
    return ppp / f / f, 1 / (f * f), (-ell * (ell + 1) / r**2 - ppp / (f * r)) / f


class Shooter:
    """
    DeltaL(omega) for fixed k0 and ell.

    dS=False: QdS problem, Dirichlet branch s = 3/2 at r_N (as in qnm_shooting.py).
    dS=True : pure dS on (r_N, r_C) with a Dirichlet wall at r_N,
              R(r_N) = 0, R'(r_N) = 1 (r_N is a regular point there); k0 is ignored.
    """

    def __init__(s, k0, ell, eps=1e-3, u0=0.1, N=1000, M=60, rmatch=None, dS=False):
        s.k0, s.ell, s.eps, s.u0, s.N, s.M, s.dS = k0, ell, eps, u0, N, M, dS
        s.rm = (RN + RC) / 2 if rmatch is None else rmatch
        s.kap = np.sqrt(Lam / 3) if dS else np.sqrt((-Lam - 3 * k0) / 3)
        if not dS:
            s.c1N = np.sqrt(6) * (33 * k0 + 46) / (60 * (3 * k0 + 2))
            s.c2N = (5283 * k0**2 + 6228 * k0 + 2764) / (560 * (9 * k0**2 + 12 * k0 + 4))
        s._cf = (lambda r: coef_dS(r, ell)) if dS else (lambda r: coef(r, k0, ell))
        s.r_in0 = RN if dS else RN + eps
        s.gin = s._grid(s.r_in0, s.rm)
        s.gout = s._grid(RC - u0, s.rm)
        s._series_setup()

    # --- RK4 on a fixed grid, coefficients precomputed at nodes and midpoints
    def _grid(s, r0, r1):
        sig = (r1 - r0) / s.N
        rs = r0 + sig * np.arange(s.N + 1)
        return sig, s._cf(rs), s._cf(rs[:-1] + sig / 2)

    def _rk(s, g, y, yp, w2):
        sig, (a0, b0, c0), (ah, bh, ch) = g
        for i in range(s.N):
            k1y, k1p = yp, -(a0[i] * yp + (w2 * b0[i] + c0[i]) * y)
            y2 = y + sig / 2 * k1y; p2 = yp + sig / 2 * k1p
            k2y, k2p = p2, -(ah[i] * p2 + (w2 * bh[i] + ch[i]) * y2)
            y3 = y + sig / 2 * k2y; p3 = yp + sig / 2 * k2p
            k3y, k3p = p3, -(ah[i] * p3 + (w2 * bh[i] + ch[i]) * y3)
            y4 = y + sig * k3y; p4 = yp + sig * k3p
            k4y, k4p = p4, -(a0[i + 1] * p4 + (w2 * b0[i + 1] + c0[i + 1]) * y4)
            y = y + sig / 6 * (k1y + 2 * k2y + 2 * k3y + k4y)
            yp = yp + sig / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
        return y, yp

    # --- Frobenius series at r_C, same recursion as qnm_shooting.py
    def _series_setup(s):
        M = s.M; rc = RC; k0 = s.k0; ell = s.ell

        def poly(c):
            a = np.zeros(M); a[:len(c)] = c; return a

        def mul(a, b): return np.convolve(a, b)[:M]

        def div(a, b):
            q = np.zeros(M)
            for n in range(M):
                q[n] = (a[n] - np.dot(q[:n], b[n:0:-1])) / b[0]
            return q

        def der(a): return np.r_[np.arange(1, M) * a[1:], 0.]

        r_u = poly([rc, -1]); r2 = mul(r_u, r_u)
        f_u = mul(poly([0, 1]), poly([2 * rc, -1])) / 3
        if s.dS:
            Q_u = poly([1.0])
        else:
            D_u = k0 * r2; D_u[0] += 1
            N_u = -2 * Lam / 3 * r2; N_u[0] += 1
            Q_u = div(D_u, N_u)
        s.al = mul(poly([2 * rc, -1]), Q_u) / 3
        fr = poly([-2 * Lam * rc / 3, 2 * Lam / 3])
        P1u = mul(fr, Q_u) - mul(f_u, der(Q_u)) / 2
        s.be = -P1u
        s.gw = div(poly([3 / Lam]), poly([2 * rc, -1]))
        s.g0 = -ell * (ell + 1) * div(poly([0, 1]), r2) - div(mul(poly([0, 1]), P1u), r_u)

    def series_coeffs(s, w):
        w = np.atleast_1d(np.asarray(w, complex)); M = s.M
        sx = -1j * w / (2 * s.kap)
        a = np.zeros((M, w.size), complex); a[0] = 1
        gam = np.outer(s.gw, w**2) + s.g0[:, None]
        for n in range(1, M):
            kk = np.arange(1, n + 1)[:, None]; m = n - kk + sx[None, :]
            rhs = np.sum((s.al[1:n + 1, None] * m * (m - 1) + s.be[1:n + 1, None] * m + gam[1:n + 1])
                         * a[n - 1::-1][:n], axis=0)
            a[n] = -rhs / (s.al[0] * n * (n + 2 * sx))
        return sx, a

    def _out(s, w):
        sx, a = s.series_coeffs(w); u = s.u0; nn = np.arange(s.M)[:, None]
        S = np.sum(a * u**nn, 0); dS = np.sum(nn[1:] * a[1:] * u**(nn[1:] - 1), 0)
        return u**sx * S, -(sx * u**(sx - 1) * S + u**sx * dS)      # R and dR/dr

    def _in(s, w):
        if s.dS:
            return np.zeros(w.shape, complex), np.ones(w.shape, complex)
        x = s.eps; P = 1 + s.c1N * x + s.c2N * x**2
        return (np.full(w.shape, x**1.5 * P, complex),
                np.full(w.shape, x**0.5 * (1.5 * P + x * (s.c1N + 2 * s.c2N * x)), complex))

    def _integrate_in(s, y0, yp0, w2):
        return s._rk(s.gin, y0, yp0, w2)

    def DL(s, w):
        """DeltaL = L_in - L_out at r_match, for an array of frequencies."""
        w = np.atleast_1d(np.asarray(w, complex)); w2 = w**2
        y0, yp0 = s._in(w)
        yi, ypi = s._integrate_in(y0, yp0, w2)
        Ro, dRo = s._out(w)
        yo, ypo = s._rk(s.gout, Ro, dRo, w2)
        return ypi / yi - ypo / yo

    def DL1(s, w):
        return complex(s.DL(np.array([complex(w)]))[0])


class ShooterNC(Shooter):
    """
    QdS problem for k0 close to k0* = -2/3. The regular point r_D = 1/sqrt(-k0)
    approaches r_N and the coefficients change on the scale r_N - r_D, so the
    inner side is integrated in t = log(x), x = r - r_N, with Nt RK4 steps,
    starting at eps = eps_frac * (r_N - r_D). D and N are written in x to avoid
    cancellations: N = -(2/3) x (2 r_N + x), D = (1 + 3 k0/2) + k0 x (2 r_N + x).
    """

    def __init__(s, k0, ell, eps=None, eps_frac=1e-3, Nt=4000, **kw):
        s.gap = RN - 1 / np.sqrt(-k0)
        eps = s.gap * eps_frac if eps is None else eps
        s.Nt = Nt
        super().__init__(k0, ell, eps=eps, **kw)
        xm = s.rm - RN; t0, t1 = np.log(eps), np.log(xm)
        s.dt = (t1 - t0) / Nt
        ts = t0 + s.dt * np.arange(Nt + 1)
        s.xin = (np.exp(ts), np.exp(ts[:-1] + s.dt / 2))
        s.cin = (s._cfx(s.xin[0]), s._cfx(s.xin[1]))

    def _cfx(s, x):
        k0, ell = s.k0, s.ell; r = RN + x
        f = 1 - Lam * r**2 / 3; fp = -2 * Lam * r / 3
        Nf = -(2 * Lam / 3) * x * (2 * RN + x); Np = -4 * Lam * r / 3
        D = (1 + 1.5 * k0) + k0 * x * (2 * RN + x); Dp = 2 * k0 * r
        h = f * D / Nf; hp = ((fp * D + f * Dp) * Nf - f * D * Np) / Nf**2
        ppp = (fp * h + f * hp) / 2
        P2 = h; P1 = ppp / f; Q = -ell * (ell + 1) / r**2 - ppp / (f * r)
        return P1 / P2, 1 / (f * P2), Q / P2

    def _integrate_in(s, y, p, w2):
        dt = s.dt; (x0, xh) = s.xin; ((a0, b0, c0), (ah, bh, ch)) = s.cin
        for i in range(s.Nt):
            X0, XH, X1 = x0[i], xh[i], x0[i + 1]
            k1y = X0 * p; k1p = -X0 * (a0[i] * p + (w2 * b0[i] + c0[i]) * y)
            y2 = y + dt / 2 * k1y; p2 = p + dt / 2 * k1p
            k2y = XH * p2; k2p = -XH * (ah[i] * p2 + (w2 * bh[i] + ch[i]) * y2)
            y3 = y + dt / 2 * k2y; p3 = p + dt / 2 * k2p
            k3y = XH * p3; k3p = -XH * (ah[i] * p3 + (w2 * bh[i] + ch[i]) * y3)
            y4 = y + dt * k3y; p4 = p + dt * k3p
            k4y = X1 * p4; k4p = -X1 * (a0[i + 1] * p4 + (w2 * b0[i + 1] + c0[i + 1]) * y4)
            y = y + dt / 6 * (k1y + 2 * k2y + 2 * k3y + k4y)
            p = p + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
        return y, p


# %% ROOT FINDING

def axis_roots(sh, ylo, yhi, n=400, mmax=40):
    """
    Zeros of DeltaL on the imaginary axis, omega = -i y, y in [ylo, yhi].
    DeltaL is real there, so zeros are sign changes. The grid is refined around
    the poles y = m*kappa, where the two exponents at r_C differ by an integer;
    a sign change is kept only if |DeltaL| at the bracketed root is < 1e-6
    (a pole gives a large value).
    """
    ys = list(np.linspace(ylo, yhi, n))
    for m in range(1, mmax):
        yp = m * sh.kap
        if ylo - 0.05 < yp < yhi + 0.05:
            d = np.logspace(-11, -2, 28); ys += list(yp - d) + list(yp + d)
    ys = np.array(sorted(y for y in ys if ylo <= y <= yhi
                         and all(abs(y - m * sh.kap) > 5e-12 for m in range(1, mmax))))
    v = sh.DL(-1j * ys).real
    g = lambda y: sh.DL(np.array([-1j * y]))[0].real
    out = []
    for i in range(len(ys) - 1):
        if np.isfinite(v[i]) and np.isfinite(v[i + 1]) and np.sign(v[i]) != np.sign(v[i + 1]):
            try:
                yr = brentq(g, ys[i], ys[i + 1], xtol=1e-14, rtol=1e-15)
            except Exception:
                continue
            if abs(g(yr)) < 1e-6:
                out.append(yr)
    return out


def complex_root(sh, guess, tol=1e-13, maxit=60):
    """Secant iteration in the complex plane; returns (omega, |DeltaL(omega)|)."""
    z0 = complex(guess); z1 = z0 * (1 + 1e-6) + 1e-7
    f0 = sh.DL1(z0); f1 = sh.DL1(z1)
    for _ in range(maxit):
        if f1 == f0:
            break
        z2 = z1 - f1 * (z1 - z0) / (f1 - f0)
        z0, f0 = z1, f1; z1 = z2; f1 = sh.DL1(z1)
        if abs(z1 - z0) < tol * max(1, abs(z1)):
            break
    return z1, abs(f1)
