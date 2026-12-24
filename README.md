# quasi-desitter-qnm

### Massless Scalar Quasinormal Modes on a Quasi-de Sitter Metric

This project computes the quasinormal mode (QNM) spectrum of a massless scalar field on a quasi-de Sitter metric, using a shooting method with arbitrary-precision arithmetic (`mpmath`).

The calculation is part of:
- G. Bianchini, O. Luongo, *"Quasinormal modes of massless scalar perturbations on a quasi-de Sitter spacetime"* (in preparation).

The metric was introduced in:

- R. Giambò, O. Luongo, *"De Sitter-like Configurations with Asymptotic Quintessence Environment"*, Class. Quantum Grav. **41**, 125005 (2024). [doi:10.1088/1361-6382/ad43a9](https://doi.org/10.1088/1361-6382/ad43a9)

further explored in:

- D. Corona, R. Giambò, O. Luongo, *"Motion of test particles in quasi anti-de Sitter regular black holes"*, Int. J. Geom. Meth. Mod. Phys. **21**, 2440019 (2024). [arXiv:2402.18997](https://arxiv.org/abs/2402.18997)

with its thermodynamics studied in:

- O. Luongo, M. Azizinia, K. Boshkayev, *"Entropy of a Quasi-de Sitter Spacetime and the Role of Specific Heat"*, Entropy **28**, 43 (2026). [doi:10.3390/e28010043](https://www.mdpi.com/1099-4300/28/1/43)

The metric is

```
ds^2 = -f(r) dt^2 + dr^2/h(r) + r^2 dOmega_2^2
```

with `f = 1 - (Lambda/3) r^2`, `h = f*D/N`, `N = 1 - (2*Lambda/3) r^2`, `D = 1 + k0*r^2`. In the configuration studied here (`k0 < k0* = -(2/3)*Lambda`; at `k0 = k0*` one has `h = f` and the metric is pure de Sitter), the domain is `r in (r_N, r_C)`, bounded by a genuine curvature singularity at `r_N` and a standard cosmological horizon at `r_C`.

---

## Code Description

### Master equation and potential

Starting from the massless Klein-Gordon equation and separating variables as `psi = e^{-i*omega*t} * Y_lm * R(r)/r`, the radial equation reduces to a Schrodinger-like form:

```
- d^2R/dr_*^2 + V(r) R = omega^2 R
```

with tortoise coordinate `dr_*/dr = 1/sqrt(f*h)`. In the code this is implemented directly in terms of `f`, `h` and their derivatives rather than the explicit closed form of `V(r)`:

```python
def P2(r): return h(r)
def P1(r): return pp_prime(r) / f(r)
def P0(r, omega): return omega**2 / f(r) - ell * (ell + 1) / r**2 - pp_prime(r) / (f(r) * r)
```

so that the master equation is written as `P2(r) R'' + P1(r) R' + P0(r,omega) R = 0`, equivalent to the Schrodinger form above after dividing by `P2`.

### Boundary conditions

At `r_N`, a Frobenius analysis gives two indicial roots, `s = 0` and `s = 3/2`. Neither diverges, and symmetry of the wave operator alone does not select a branch. The condition is fixed by the Friedrichs extension of the operator (Wald 1980), whose domain contains only functions vanishing at `r_N`: this selects `s = 3/2`, i.e. the Dirichlet condition `R -> 0`. With this condition the flux through `r_N` vanishes, so the singularity acts as a reflecting boundary. At `r_C`, the physical condition is purely outgoing waves. Near the horizon `r_* ~ -ln(u)/(2*kappa)`, with `u = r_C - r`, so `e^{i*omega*r_*} = u^{-i*omega/(2*kappa)}` and the indicial exponent is `s = -i*omega/(2*kappa)`, `kappa = sqrt((-Lambda-3*k0)/3)` (the surface gravity of the cosmological horizon).

### Local series

Both boundary conditions are implemented as local Frobenius series, not just the leading power:

```python
def R_rN(x):
    return x**mp.mpf('1.5') * (1 + c1N * x + c2N * x**2)

def R_rC(u, omega):
    s, a = a_rC(omega)
    return u**s * mp.fsum(a[n] * u**n for n in range(M))
```

`c1N`, `c2N` are general in `k0` and `ell` (they turn out to be independent of `ell` up to this order). At `r_C` the coefficients `a_n` are obtained from the Frobenius recursion, after expanding the coefficients of the equation in powers of `u = r_C - r`, and the series is truncated at `M = 60`. The series converges for `u < r_C - r_N`. The residual near `r_N` scales as `O(x^3)`, as the truncation order predicts, and near `r_C` the results do not change between `M = 40` and `M = 80`.

### Integrator

A standard 4th-order Runge-Kutta integrator, run in `mpmath`'s arbitrary-precision arithmetic (not machine floats), carries each series solution from near its boundary to a common matching point. The leg from `r_C` starts at a finite distance `u0 = 0.1` from the horizon, where the series at order `M` is accurate to many more digits than needed. Starting much closer to the horizon with a low-order series would let the truncation error, which acts as a small ingoing wave, grow by a factor of order `(u_match/u0)^(|Im(omega)|/kappa)` before reaching the matching point.

```python
def rk4_step(r, y, sigma, omega):
    k1 = F(r, y, omega)
    y2_ = (y[0] + sigma / 2 * k1[0], y[1] + sigma / 2 * k1[1])
    k2 = F(r + sigma / 2, y2_, omega)
    ...
```

With the series at order `M` and a finite `u0`, the default precision (`mp.mp.dps = 15`) and `N = 1000` steps per leg are enough to reproduce all the modes of the paper to six decimal places.

### Matching and root-finding

The two integrated solutions are compared at the matching point through their logarithmic derivative, `L_in - L_out`, rather than the raw Wronskian:

```python
def make_DeltaL(eps, u0, r_match, N):
    def DeltaL(omega):
        ...
        return L_in - L_out
    return DeltaL
```

This is because the raw Wronskian's magnitude depends on the series normalization and decreases monotonically with `Im(omega)` regardless of the underlying physics, making it useless as a root-finding target. The logarithmic derivative is scale-invariant. Since `W = -R_in * R_out * DeltaL` at the matching point, the two criteria are equivalent as long as `r_match` does not fall exactly on a node of the mode, which does not happen for a generic choice.

The matching point is the midpoint `(r_N + r_C)/2`. The roots do not depend on this choice, which is checked during refinement.

### Search and refinement

`scan_grid` prints `|DeltaL(omega)|` over a grid of trial frequencies, used to locate candidate modes by eye before refining them:

```python
def scan_grid(DL, re_vals, im_vals):
    for im in im_vals:
        row = [abs(DL(mp.mpc(re, im))) for re in re_vals]
        print(...)
```

For the paper, the search was made systematic: `|DeltaL|` is first computed on a coarse grid over `Re(omega) in [0,20]`, `Im(omega) in [-6.1,1]`, and each local minimum is refined. On the imaginary axis `DeltaL` is real, so its zeros are located as sign changes. Near `omega = -i*n*kappa`, where `DeltaL` has poles and modes can sit very close to them, the scan is repeated with a much finer step.

`refine_mode` takes a rough candidate, converges it, and then repeats the calculation changing one numerical parameter at a time: `eps`, `u0`, the number of steps `N`, the matching point and the truncation order `M`. The largest change of Re and Im with respect to the reference value is reported as the uncertainty. A full refinement takes a few minutes.

### Mode tracking in `k0`

`track_modes.py` follows each mode continuously in `k0` (Fig. 3 of the paper). The modes are labeled by their `n` at `k0 = -5/3` and followed in both directions, toward `-10` and toward `-0.9`, using the frequencies at the previous values of `k0` as the starting point, without reordering them by `Im(omega)`. The step in `k0` is `0.05`, refined to `0.005` in `[-1.2, -0.9]` and to `1e-4` in `[-0.9864, -0.9824]`, around the exceptional point of `ell = 3`. When two close modes on the imaginary axis are lost together, they have coalesced: the two members of the pair are then searched separately, starting from small real parts of opposite sign. For `ell = 3` the script places the coalescence between `k0 = -0.98441277` and `k0 = -0.98441077`.

### Pure de Sitter limit

`ds_limit.py` contains the three problems compared in Sec. IV B of the paper.

- Pure dS on `(r_N, r_C)` with a Dirichlet wall at `r_N = r_C/sqrt(2)`. With `z = H^2 r^2` and `H = sqrt(Lambda/3)`, the solution outgoing at `r_C` is a Gauss hypergeometric function, and the Dirichlet condition becomes `2F1(a, b; 1 - i*omega/H; 1/2) = 0`, with `a = (ell - i*omega/H)/2`, `b = (ell + 3 - i*omega/H)/2`. The roots are computed with `mpmath` and compared with the shooting method applied to the same problem, which reproduces them to at least ten digits. For `ell = 0` the root is `-i*sqrt(Lambda/6)`.
- The quasinormal frequencies of pure dS, `-i*H*(ell + 2n')` and `-i*H*(ell + 3 + 2n')`.
- The QdS spectrum followed from `k0 = -0.9` to `k0 = -0.66667`. Close to `k0*` the regular point `r_D = 1/sqrt(-k0)` approaches `r_N` and the coefficients of the equation change on the scale `r_N - r_D`, so the inner side is integrated in the variable `log(r - r_N)`, starting at a distance from `r_N` much smaller than `r_N - r_D` (`ShooterNC` in `qds_tools.py`).

### Files

- `qnm_shooting.py`: the shooting method for one configuration, with search and refinement tools. The modes in the tables of the paper are obtained with this script.
- `qds_tools.py`: the same method, vectorised with `numpy` so that `DeltaL` is evaluated on many frequencies at once. The arithmetic is float64, with the same precision as `mp.mp.dps = 15` in `qnm_shooting.py`. It also contains the pure dS problem with a wall (`Shooter(..., dS=True)`) and the integration near `k0*` (`ShooterNC`).
- `track_modes.py`: mode tracking in `k0` (Fig. 3).
- `ds_limit.py`: pure de Sitter limit (Sec. IV B and its figure).

---

## Usage

```bash
pip install -r requirements.txt
```

Edit the `CONFIGURATION` cell at the top of `qnm_shooting.py` to set `k0` and `ell` (the paper uses `ell = 0, 1, 2, 3`), then run the `SCAN` cell to locate a candidate and the `REFINE` cell to converge it with an uncertainty estimate. The file is organized in `# %%` cells (Spyder / VS Code style) so each step can be re-run independently without recomputing the setup.

The other two scripts run from the command line:

```bash
python track_modes.py 3          # tracking for ell = 3 (or 0,1,2,3), writes tracking_l3.csv, about 15 min per ell
python ds_limit.py               # dS with a wall: exact roots vs shooting, and the pure dS frequencies, a few seconds
python ds_limit.py track         # also the QdS spectrum toward k0*, writes ds_limit_tracking.csv, about 30 min
```

---

## Known limitations

- The series at `r_C` converges for `u < r_C - r_N`, so `u0` and the matching point must stay inside this radius.
- The Frobenius normalization `a_0 = 1` is singular at `omega = -i*n*kappa`, where the recursion denominator vanishes. Root-finding should not start exactly at these points.
- Modes have been computed up to `|Im(omega)| = 6.1`. Much more damped modes would need a higher `M` or a different method, such as Leaver's continued fraction.
- `mp.mp.dps = 15` is set inside the script, so changing the precision from outside has no effect.
- Close to `k0* = -2/3` the inner series at `r_N` converges only for `r - r_N < r_N - r_D`, so `qnm_shooting.py` with a fixed `eps` is not reliable there: use `ShooterNC`.

---

## Changelog

- **v2.1** (December 2026). Mode tracking in `k0` and location of the exceptional point for `ell = 3` (`track_modes.py`); pure de Sitter limit, with the exact solution of dS with a Dirichlet wall at `r_N` (`ds_limit.py`); vectorised version of the method (`qds_tools.py`). `qnm_shooting.py` and the numerical results of v2.0 are unchanged.
- **v2.0** (November 2026). Boundary condition at `r_N` justified through the Friedrichs extension; spectrum extended to `ell = 0, 1`; systematic search of the complex plane documented. Numerical results for `ell = 2, 3` unchanged.
- **v1.2** (October 2026). Series at `r_C` truncated at `M = 60` through the Frobenius recursion, integration started at finite `u0 = 0.1`, matching at the midpoint. The Aitken extrapolation is replaced by a direct check on the numerical parameters.
- **v1.1** (October 2026). Corrected outgoing boundary condition at `r_C`: `s = -i*omega/(2*kappa)`.
- **v1.0** (August 2026). First release.
