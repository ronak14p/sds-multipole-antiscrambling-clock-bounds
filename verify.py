#!/usr/bin/env python3
"""Unified Clean-Room High-Precision Verification Suite (Reconciled Stage 4)
Track: Path (A) -- sds-multipole-antiscrambling-clock-bounds

Independently verifies all four pillars of the 4D Schwarzschild-de Sitter
multipole anti-scrambling phase diagram, operator-valued S^2 Wiesbrock HSMI
criteria, SO(3)-invariant vs. SO(3)-covariant multipole crossed products, and
exact finite-x / clock-bandwidth / band-limited / CLPW / Han-Hu bounds on
crossed-product non-traciality, reconciling all 14 Stage 3 red-team findings
(A1-A14).

Run strictly CPU-only at low priority:
  set -o pipefail
  CUDA_VISIBLE_DEVICES="" nice -n 19 \
    python3 \
    verify.py | tee logs/verify_py.log
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import mpmath as mp
import numpy as np
import scipy
from scipy import special
import sympy as sp

# Deterministic threading hygiene
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

ROOT_DIR = Path(__file__).resolve().parent
LOG_DIR = ROOT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
JSON_PATH = LOG_DIR / "verification_results.json"
LOG_PATH = LOG_DIR / "verify_py.log"


class VerificationHarness:
    """Bit-for-bit deterministic assertion tracker (zero timings in JSON/log)."""

    def __init__(self) -> None:
        self.records: List[Dict[str, Any]] = []
        self.lines: List[str] = []

    def log(self, msg: str = "") -> None:
        self.lines.append(msg)
        print(msg, flush=True)

    def check(self, module: str, name: str, condition: bool, details: Dict[str, Any]) -> None:
        passed = bool(condition)
        rec = {
            "module": module,
            "name": name,
            "status": "PASS" if passed else "FAIL",
            "details": details,
        }
        self.records.append(rec)
        tag = "[PASS]" if passed else "[FAIL]"
        summary = ", ".join(f"{k}={v}" for k, v in details.items())
        self.log(f"  {tag} {module}::{name} | {summary}")

    def summary(self) -> Dict[str, Any]:
        total = len(self.records)
        passed = sum(1 for r in self.records if r["status"] == "PASS")
        failed = total - passed
        return {
            "total": total,
            "passed": passed,
            "failed": failed,
            "skipped": 0,
            "all_passed": (failed == 0),
        }


# =============================================================================
# High-Precision Quadrature Utilities (Cached Gauss-Legendre at active mp.dps)
# =============================================================================

_GL_CACHE: Dict[Tuple[int, int], Tuple[List[mp.mpf], List[mp.mpf]]] = {}
_GL_MAT_CACHE: Dict[Tuple[int, int], Tuple[List[mp.mpf], List[mp.mpf], List[List[mp.mpf]]]] = {}


def gl_nodes_weights(n: int) -> Tuple[List[mp.mpf], List[mp.mpf]]:
    """Compute and cache n-point Gauss-Legendre nodes/weights on [-1, 1] at current mp.dps."""
    key = (n, mp.mp.dps)
    if key in _GL_CACHE:
        return _GL_CACHE[key]
    xs: List[mp.mpf] = []
    ws: List[mp.mpf] = []
    m = (n + 1) // 2
    tol = mp.mpf(10) ** (-(mp.mp.dps - 3))
    for i in range(1, m + 1):
        x = mp.cos(mp.pi * (i - mp.mpf("0.25")) / (n + mp.mpf("0.5")))
        for _ in range(20):
            p0 = mp.mpf(1)
            p1 = x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1)
            dx = p1 / dp
            x -= dx
            if abs(dx) < tol:
                break
        w = 2 / ((1 - x * x) * dp * dp)
        xs.append(x)
        ws.append(w)
        if not (n % 2 == 1 and i == m):
            xs.append(-x)
            ws.append(w)
    pairs = sorted(zip(xs, ws), key=lambda pair: pair[0])
    res = ([p[0] for p in pairs], [p[1] for p in pairs])
    _GL_CACHE[key] = res
    return res


def gl_right_int_matrix(n: int) -> Tuple[List[mp.mpf], List[mp.mpf], List[List[mp.mpf]]]:
    """Cached spectral antiderivative matrix M_{ij} computing int_{x_i}^1 p(x) dx from n-pt GL values."""
    key = (n, mp.mp.dps)
    if key in _GL_MAT_CACHE:
        return _GL_MAT_CACHE[key]
    xs, ws = gl_nodes_weights(n)
    P = [[mp.mpf(1)] * n, list(xs)]
    for r in range(2, n + 1):
        P.append([((2 * r - 1) * x * P[r - 1][i] - (r - 1) * P[r - 2][i]) / r for i, x in enumerate(xs)])
    M = [[mp.mpf(0)] * n for _ in range(n)]
    for i in range(n):
        c0 = 1 - xs[i]
        diffs = [P[r - 1][i] - P[r + 1][i] for r in range(1, n)]
        for j in range(n):
            s = c0 + mp.fsum(P[r][j] * diffs[r - 1] for r in range(1, n))
            M[i][j] = (ws[j] / 2) * s
    res = (xs, ws, M)
    _GL_MAT_CACHE[key] = res
    return res


def gl_interval(n: int, a: mp.mpf, b: mp.mpf) -> Tuple[List[mp.mpf], List[mp.mpf]]:
    xs, ws = gl_nodes_weights(n)
    mid = (a + b) / 2
    half = (b - a) / 2
    return [mid + half * x for x in xs], [half * w for w in ws]


def composite_gl(n_per_panel: int, breaks: List[mp.mpf]) -> Tuple[List[mp.mpf], List[mp.mpf]]:
    nodes: List[mp.mpf] = []
    weights: List[mp.mpf] = []
    for a, b in zip(breaks[:-1], breaks[1:]):
        xn, xw = gl_interval(n_per_panel, a, b)
        nodes.extend(xn)
        weights.extend(xw)
    return nodes, weights


# =============================================================================
# Core Physics Kernels (M1 & M2)
# =============================================================================

def mu_cosmo(xi: mp.mpf) -> mp.mpf:
    return (1 - xi) * (2 + xi) / (1 + xi + xi * xi)


def mu_bh(xi: mp.mpf) -> mp.mpf:
    return -(1 - xi) * (1 + 2 * xi) / (1 + xi + xi * xi)


def nu_from_mu(mu: mp.mpf) -> mp.mpf:
    return -mp.mpf("0.5") + mp.sqrt(mp.mpf("0.25") + mu)


def G_cosmo_z(mu: mp.mpf, z: mp.mpf) -> mp.mpf:
    """Exact cosmological-horizon Green's function G_mu(cos Theta) = -P_nu(-z) / (4 sin(pi nu))."""
    nu = nu_from_mu(mu)
    return -mp.legendre(nu, -z) / (4 * mp.sin(mp.pi * nu))


def G_bh_z(mu_b: mp.mpf, z: mp.mpf) -> mp.mpf:
    """Exact black-hole-horizon Mehler/elliptic/Legendre kernel G_{mu_b}(cos Theta) > 0 (A4 reconciled)."""
    abs_mub = -mu_b
    if abs_mub > mp.mpf("0.25"):
        tau_b = mp.sqrt(abs_mub - mp.mpf("0.25"))
        nu_b = -mp.mpf("0.5") + 1j * tau_b
        return mp.re(mp.legendre(nu_b, -z)) / (4 * mp.cosh(mp.pi * tau_b))
    if abs(abs_mub - mp.mpf("0.25")) < mp.mpf("1e-50"):
        return mp.ellipk((1 + z) / 2) / (2 * mp.pi)
    nu_b = -mp.mpf("0.5") + mp.sqrt(mp.mpf("0.25") - abs_mub)
    return -mp.legendre(nu_b, -z) / (4 * mp.sin(mp.pi * nu_b))


def find_theta_star(xi: mp.mpf) -> mp.mpf:
    """Unique root Theta_*(xi) in (0, pi/2) of P_{nu(xi)}(-cos Theta) = 0 via y = ln(sin(Theta/2))."""
    with mp.workdps(max(mp.mp.dps + 60, 130)):
        xi_hi = mp.mpf(xi)
        mu = mu_cosmo(xi_hi)
        nu = nu_from_mu(mu)

        def f_y(y: mp.mpf) -> mp.mpf:
            return mp.legendre(nu, -1 + 2 * mp.exp(2 * y))

        if xi_hi < mp.mpf("0.15"):
            y0 = mp.log(mp.sin((mp.pi / 2 - xi_hi) / 2))
        else:
            y0 = -mp.euler - mp.psi(0, nu + 1) - (mp.pi / 2) * mp.cot(mp.pi * nu)
        lo = y0 - mp.mpf("0.5")
        hi = min(mp.log(mp.sqrt(mp.mpf("0.5"))), y0 + mp.mpf("0.5"))
        while f_y(lo) >= 0:
            lo -= mp.mpf("1.0")
        while f_y(hi) <= 0:
            hi = (hi + mp.log(mp.sqrt(mp.mpf("0.5")))) / 2
            if abs(hi - mp.log(mp.sqrt(mp.mpf("0.5")))) < mp.mpf("1e-20"):
                hi = mp.log(mp.sqrt(mp.mpf("0.5")))
                break
        for _ in range(20):
            mid = (lo + hi) / 2
            if f_y(mid) < 0:
                lo = mid
            else:
                hi = mid
        y_root = mp.findroot(f_y, (lo, hi), solver="anderson", tol=mp.mpf("1e-100"))
        th_root = 2 * mp.asin(mp.exp(y_root))
    return +th_root


# =============================================================================
# MODULE 1: M1_Horizon_and_Legendre_Exact
# =============================================================================

def run_m1(h: VerificationHarness) -> Dict[str, Any]:
    mod = "M1_Horizon_and_Legendre_Exact"
    h.log(f"\n=== {mod} ===")
    results: Dict[str, Any] = {}

    # 1.1 Symbolic [M, L, T] dimensional consistency
    M_dim, L_dim, T_dim = sp.symbols("M L T", positive=True)
    dims = {
        "G_N": M_dim ** (-1) * L_dim ** 3 * T_dim ** (-2),
        "hbar": M_dim * L_dim ** 2 * T_dim ** (-1),
        "c": L_dim * T_dim ** (-1),
        "Lambda": L_dim ** (-2),
        "r_c": L_dim,
        "r_b": L_dim,
        "M_bh": M_dim,
        "T_time": T_dim,
        "P_null": M_dim * L_dim * T_dim ** (-1),
        "a_mod": sp.Integer(1),
        "G_mu": sp.Integer(1),
    }
    dim_Lambda_rc2 = sp.simplify(dims["Lambda"] * dims["r_c"] ** 2)
    dim_mu = sp.simplify(dim_Lambda_rc2)
    dim_2GNM_c2rc = sp.simplify(dims["G_N"] * dims["M_bh"] / (dims["c"] ** 2 * dims["r_c"]))
    dim_kappa_c_freq = sp.simplify(dims["c"] * dim_mu / dims["r_c"])
    dim_beta_c = sp.simplify(1 / dim_kappa_c_freq)
    dim_T_over_beta = sp.simplify(dims["T_time"] / dim_beta_c)
    dim_Delta_Sc = sp.simplify(dims["c"] ** 3 * dims["r_c"] ** 2 / (dims["hbar"] * dims["G_N"]))
    dim_kappa_sh_phys = sp.simplify(dims["G_N"] / (dims["hbar"] * dims["c"] ** 3))
    dim_eikonal_delta = sp.simplify(dim_kappa_sh_phys * dims["P_null"] ** 2 * dims["G_mu"])
    dim_sigma_E_phys = sp.simplify(dims["hbar"] * dim_kappa_c_freq * sp.sqrt(dims["a_mod"]))
    dim_energy = M_dim * L_dim ** 2 * T_dim ** (-2)

    dim_ok = (
        dim_Lambda_rc2 == 1
        and dim_mu == 1
        and dim_2GNM_c2rc == 1
        and dim_kappa_c_freq == T_dim ** (-1)
        and dim_beta_c == T_dim
        and dim_T_over_beta == 1
        and dim_Delta_Sc == 1
        and dim_eikonal_delta == 1
        and sp.simplify(dim_sigma_E_phys / dim_energy) == 1
        and dims["G_mu"] == 1
    )
    h.check(
        mod,
        "symbolic_MLT_dimensional_consistency",
        dim_ok,
        {
            "Lambda_rc2": str(dim_Lambda_rc2),
            "Delta_Sc": str(dim_Delta_Sc),
            "eikonal_delta": str(dim_eikonal_delta),
            "sigma_E_phys": str(dim_sigma_E_phys),
            "kappa_c_freq": str(dim_kappa_c_freq),
            "G_mu": str(dims["G_mu"]),
        },
    )

    # 1.2 Exact algebraic two-horizon identities & recoil/Nariai prefactors (SymPy)
    r, rc, xi_s, GN, Lam, M_s, T_s, beta_c_s = sp.symbols(
        "r r_c xi G_N Lambda M T beta_c", positive=True
    )
    rb = xi_s * rc
    r0 = -(rb + rc)
    Lam_expr = 3 / ((1 + xi_s + xi_s ** 2) * rc ** 2)
    twoGNM_expr = xi_s * (1 + xi_s) * rc / (1 + xi_s + xi_s ** 2)

    f_lapse = 1 - (Lam_expr / 3) * r ** 2 - twoGNM_expr / r
    f_factored = -(Lam_expr / (3 * r)) * (r - r0) * (r - rb) * (r - rc)
    lapse_diff = sp.simplify(sp.together(f_lapse - f_factored))

    mu_expr = sp.simplify(Lam_expr * rc ** 2 - 1)
    mu_target = (1 - xi_s) * (2 + xi_s) / (1 + xi_s + xi_s ** 2)
    mu_diff = sp.simplify(mu_expr - mu_target)
    dmu_dxi = sp.factor(sp.diff(mu_target, xi_s))

    fp_rc = sp.simplify(sp.diff(f_lapse, r).subs(r, rc))
    fp_rc_diff = sp.simplify(fp_rc + mu_target / rc)

    Delta_Sc_expr = sp.simplify(sp.pi * rc ** 2 / GN - sp.pi / (Lam_expr * GN))
    Delta_Sc_target = sp.pi * mu_target / (Lam_expr * GN)
    Delta_Sc_diff = sp.simplify(Delta_Sc_expr - Delta_Sc_target)

    Lam_rb2 = sp.simplify(Lam_expr * rb ** 2)
    mu_b_expr = sp.simplify(Lam_rb2 - 1)
    mu_b_target = -(1 - xi_s) * (1 + 2 * xi_s) / (1 + xi_s + xi_s ** 2)
    mu_b_diff = sp.simplify(mu_b_expr - mu_b_target)

    fp_rb = sp.simplify(sp.diff(f_lapse, r).subs(r, rb))
    fp_rb_diff = sp.simplify(fp_rb - (-mu_b_target) / rb)

    kappa_c_expr = mu_target / (2 * rc)
    kappa_b_expr = (-mu_b_target) / (2 * rb)
    kappa_ratio_diff = sp.simplify(kappa_b_expr / kappa_c_expr - (2 * xi_s + 1) / (xi_s * (xi_s + 2)))
    kappa_gap = sp.factor(kappa_b_expr - kappa_c_expr)
    kappa_gap_target = (1 - xi_s) ** 2 * (1 + xi_s) / (2 * xi_s * (1 + xi_s + xi_s ** 2) * rc)
    kappa_gap_diff = sp.simplify(kappa_gap - kappa_gap_target)

    xi0_sym = (1 + sp.sqrt(13)) / 6
    xi_sf_sym = (sp.sqrt(3) - 1) / 2
    xi0_diff = sp.simplify(mu_b_target.subs(xi_s, xi0_sym) + sp.Rational(1, 4))
    xi_sf_diff = sp.simplify(mu_target.subs(xi_s, xi_sf_sym) - 1)

    # Recoil (2 - mu = 3*(2 G_N M / r_c)) and Nariai s-wave prefactor identities
    recoil_gap_diff = sp.simplify((2 - mu_target) - 3 * (twoGNM_expr / rc))
    recoil_pref_diff = sp.simplify(16 * sp.pi * GN * (3 / (4 * sp.pi * (6 * GN * M_s / rc))) - 2 * rc / M_s)
    ksh_sym = 16 * sp.pi * GN * sp.exp(2 * sp.pi * T_s / beta_c_s)
    swave_pref_diff = sp.simplify(
        (-ksh_sym / (4 * sp.pi * mu_target))
        - (-4 * sp.pi * sp.exp(2 * sp.pi * T_s / beta_c_s) / (Delta_Sc_target * Lam_expr))
    )

    alg_ok = all(
        d == 0
        for d in [
            lapse_diff, mu_diff, fp_rc_diff, Delta_Sc_diff, mu_b_diff, fp_rb_diff,
            kappa_ratio_diff, kappa_gap_diff, xi0_diff, xi_sf_diff,
            recoil_gap_diff, recoil_pref_diff, swave_pref_diff,
        ]
    ) and sp.simplify(dmu_dxi + 3 * (1 + 2 * xi_s) / (1 + xi_s + xi_s ** 2) ** 2) == 0
    h.check(
        mod,
        "exact_algebraic_two_horizon_identities",
        alg_ok,
        {
            "lapse_factored_diff": str(lapse_diff),
            "dmu_dxi": str(dmu_dxi),
            "kappa_b_minus_kappa_c": str(kappa_gap),
            "xi0_eq_1_plus_sqrt13_over_6": "exact",
        },
    )

    # 1.3 50-digit mpmath PDE check (-nabla_{S^2}^2 - mu) G_mu(cos Theta) = 0 and monotonicity
    mp.mp.dps = 65
    max_pde_res = mp.mpf(0)
    mono_ok = True
    for xi_str in ["0.1", "0.3", "0.5", "0.75", "0.9"]:
        xi = mp.mpf(xi_str)
        mu = mu_cosmo(xi)
        for th_str in ["0.3", "0.9", "1.6", "2.4"]:
            th = mp.mpf(th_str)
            z0 = mp.cos(th)
            g0 = G_cosmo_z(mu, z0)
            g1 = mp.diff(lambda z: G_cosmo_z(mu, z), z0, 1)
            g2 = mp.diff(lambda z: G_cosmo_z(mu, z), z0, 2)
            pde_res = abs(-(1 - z0 * z0) * g2 + 2 * z0 * g1 - mu * g0)
            if pde_res > max_pde_res:
                max_pde_res = pde_res
            if not (g1 > 0):
                mono_ok = False
    h.check(
        mod,
        "legendre_pde_and_monotonicity_50digit",
        max_pde_res < mp.mpf("1e-50") and mono_ok,
        {"max_pde_residual": mp.nstr(max_pde_res, 8), "strictly_decreasing": mono_ok},
    )

    # 1.4 50-digit Legendre series projection (l = 0..10) on cosmological horizon
    max_proj_cosmo_res = mp.mpf(0)
    proj_table_cosmo: List[Dict[str, Any]] = []
    for xi_str in ["0.2", "0.5", "0.85"]:
        xi = mp.mpf(xi_str)
        mu = mu_cosmo(xi)
        nu = nu_from_mu(mu)
        for l_idx in range(11):
            val = 2 * mp.quad(
                lambda v: (-mp.legendre(nu, -1 + 2 * v) / (4 * mp.sin(mp.pi * nu)))
                * mp.legendre(l_idx, 1 - 2 * v),
                [0, 1],
            )
            exact = 1 / (2 * mp.pi * (l_idx * (l_idx + 1) - mu))
            res = abs(val - exact)
            if res > max_proj_cosmo_res:
                max_proj_cosmo_res = res
            if xi_str == "0.5":
                proj_table_cosmo.append(
                    {"l": l_idx, "exact": mp.nstr(exact, 20), "residual": mp.nstr(res, 6)}
                )
    h.check(
        mod,
        "legendre_projection_l0_to_l10_50digit",
        max_proj_cosmo_res < mp.mpf("1e-50"),
        {"max_projection_residual": mp.nstr(max_proj_cosmo_res, 8), "ell_range": "0..10"},
    )

    # 1.5 50-digit strictly positive black-hole Mehler/elliptic/Legendre kernel (A4 reconciled)
    xi0_mp = (1 + mp.sqrt(13)) / 6
    bh_checks: List[Dict[str, Any]] = []
    bh_all_pos = True
    max_bh_proj_res = mp.mpf(0)
    max_bh_ell_diff = mp.mpf(0)
    for label, xi in [
        ("0.1", mp.mpf("0.1")),
        ("0.3", mp.mpf("0.3")),
        ("0.5", mp.mpf("0.5")),
        ("xi_0", xi0_mp),
        ("0.8", mp.mpf("0.8")),
        ("0.95", mp.mpf("0.95")),
    ]:
        mub = mu_bh(xi)
        abs_mub = -mub
        if label == "xi_0":
            regime = "elliptic_K"
        elif abs_mub > mp.mpf("0.25"):
            regime = "mehler_complex"
        else:
            regime = "legendre_real"
        g_antipode = G_bh_z(mub, mp.mpf("-1"))
        g_equator = G_bh_z(mub, mp.mpf("0"))
        g_near_pole = G_bh_z(mub, mp.mpf("0.99"))
        if not (g_near_pole > g_equator > g_antipode > 0):
            bh_all_pos = False
        if label == "xi_0":
            # Verify P_{-1/2}(-z) / 4 == (1/(2*pi)) K((1+z)/2) to 60 digits
            for zv in [mp.mpf("-1"), mp.mpf("0"), mp.mpf("0.5")]:
                g_leg = mp.re(-mp.legendre(mp.mpf("-0.5"), -zv) / (4 * mp.sin(-mp.pi / 2)))
                g_ell = mp.ellipk((1 + zv) / 2) / (2 * mp.pi)
                max_bh_ell_diff = max(max_bh_ell_diff, abs(g_leg - g_ell))
        for l_idx in [0, 1, 2, 5]:
            val = 2 * mp.quad(lambda v: G_bh_z(mub, 1 - 2 * v) * mp.legendre(l_idx, 1 - 2 * v), [0, 1])
            exact = 1 / (2 * mp.pi * (l_idx * (l_idx + 1) + abs_mub))
            res = abs(val - exact)
            if res > max_bh_proj_res:
                max_bh_proj_res = res
        bh_checks.append(
            {
                "xi_label": label,
                "xi": mp.nstr(xi, 15),
                "mu_b": mp.nstr(mub, 15),
                "regime": regime,
                "G_bh_antipode": mp.nstr(g_antipode, 18),
                "G_bh_equator": mp.nstr(g_equator, 18),
            }
        )
    h.check(
        mod,
        "bh_horizon_mehler_elliptic_positivity_and_projections",
        bh_all_pos and max_bh_proj_res < mp.mpf("1e-50") and max_bh_ell_diff < mp.mpf("1e-60"),
        {
            "strictly_positive_all_xi": bh_all_pos,
            "max_bh_projection_residual": mp.nstr(max_bh_proj_res, 8),
            "elliptic_xi0_diff": mp.nstr(max_bh_ell_diff, 8),
        },
    )

    # 1.6 Empty-dS recoil limit & exact small-xi c2 = 7/3 - 2*ln(2) (A13)
    delta_xi = sp.series(1 - (-sp.Rational(1, 2) + sp.sqrt(sp.Rational(1, 4) + mu_target)), xi_s, 0, 3).removeO()
    delta_ok = sp.simplify(delta_xi - (xi_s + xi_s ** 2 / 3)) == 0
    c2_sym_ok = sp.simplify((sp.Rational(1, 3) + 2 * (1 - sp.log(2))) - (sp.Rational(7, 3) - 2 * sp.log(2))) == 0
    c2_exact = mp.mpf(7) / 3 - 2 * mp.log(2)

    recoil_rows = []
    recoil_ok = delta_ok and c2_sym_ok
    for xi_str in ["1e-2", "1e-3", "1e-4", "1e-6", "1e-8"]:
        xi = mp.mpf(xi_str)
        mu = mu_cosmo(xi)
        th_s = find_theta_star(xi)
        c2_est = (mp.pi / 2 - th_s - xi) / (xi * xi)
        c3_est = (c2_est - c2_exact) / xi
        z_test = mp.cos(mp.mpf("0.7"))
        recoil_ratio = (4 * mp.pi * xi * G_cosmo_z(mu, z_test)) / z_test
        if abs(recoil_ratio - 1) > 10 * xi:
            recoil_ok = False
        if xi <= mp.mpf("1e-4") and abs(c2_est - c2_exact) > 20 * xi:
            recoil_ok = False
        recoil_rows.append(
            {
                "xi": xi_str,
                "theta_star_rad": mp.nstr(th_s, 25),
                "c2_estimate": mp.nstr(c2_est, 16),
                "c2_diff": mp.nstr(c2_est - c2_exact, 8),
                "c3_estimate": mp.nstr(c3_est, 10),
                "recoil_kernel_ratio_minus_1": mp.nstr(recoil_ratio - 1, 8),
            }
        )
    h.check(
        mod,
        "limit_empty_dS_recoil_and_small_xi_c2",
        recoil_ok,
        {
            "c2_exact": mp.nstr(c2_exact, 14),
            "c2_diff_at_1e-8": recoil_rows[-1]["c2_diff"],
            "c3_est_at_1e-8": recoil_rows[-1]["c3_estimate"],
        },
    )

    # 1.7 Near-Nariai symbolic cancellation, NNLO (zeta(3) - 7/8)*mu^2, and -1/12 * Theta_*^2 digamma error (A13)
    nu_s, mu_s = sp.symbols("nu mu", positive=True)
    near_nariai_exp = -sp.EulerGamma - sp.polygamma(0, nu_s + 1) - (sp.pi / 2) * sp.cot(sp.pi * nu_s)
    series_nu = sp.series(near_nariai_exp, nu_s, 0, 3).removeO()
    cancel_ok = sp.simplify(series_nu - (-1 / (2 * nu_s) + sp.zeta(3) * nu_s ** 2)) == 0
    nu_of_mu = -sp.Rational(1, 2) + sp.sqrt(sp.Rational(1, 4) + mu_s)
    series_mu = sp.series(-1 / (2 * nu_of_mu) + sp.zeta(3) * nu_of_mu ** 2, mu_s, 0, 3).removeO()
    exp_mu_ok = sp.simplify(series_mu - (-1 / (2 * mu_s) - sp.Rational(1, 2) + mu_s / 2 + (sp.zeta(3) - 1) * mu_s ** 2)) == 0
    # Exponentiating mu/2 + (zeta(3)-1)mu^2 -> 1 + mu/2 + (zeta(3) - 7/8)mu^2
    nnlo_sym = sp.series(sp.exp(mu_s / 2 + (sp.zeta(3) - 1) * mu_s ** 2), mu_s, 0, 3).removeO()
    nnlo_ok = sp.simplify(nnlo_sym - (1 + mu_s / 2 + (sp.zeta(3) - sp.Rational(7, 8)) * mu_s ** 2)) == 0

    z3 = mp.zeta(3)
    nariai_rows = []
    nariai_ok = cancel_ok and exp_mu_ok and nnlo_ok
    for eps_str in ["1e-1", "5e-2", "2e-2", "1e-2"]:
        eps = mp.mpf(eps_str)
        xi = 1 - eps
        mu = mu_cosmo(xi)
        nu = nu_from_mu(mu)
        th_s = find_theta_star(xi)
        asymp_lo = (2 / mp.sqrt(mp.e)) * mp.exp(-1 / (2 * mu))
        asymp_nlo = asymp_lo * (1 + mu / 2)
        asymp_nnlo = asymp_lo * (1 + mu / 2 + (z3 - mp.mpf(7) / 8) * mu * mu)
        asymp_dig = 2 * mp.exp(-mp.euler - mp.psi(0, nu + 1) - (mp.pi / 2) * mp.cot(mp.pi * nu))
        dig_rel = (th_s - asymp_dig) / th_s
        dig_over_th2 = dig_rel / (th_s * th_s)
        monopole_ratio = -4 * mp.pi * mu * G_cosmo_z(mu, mp.mpf("-1"))
        if abs(th_s / asymp_nlo - 1) > 2 * mu * mu or abs(th_s / asymp_nnlo - 1) > 5 * mu ** 3:
            nariai_ok = False
        if abs(monopole_ratio - 1) > 4 * mu:
            nariai_ok = False
        nariai_rows.append(
            {
                "one_minus_xi": eps_str,
                "mu": mp.nstr(mu, 14),
                "theta_star_rad": mp.nstr(th_s, 18),
                "rel_err_LO": mp.nstr(th_s / asymp_lo - 1, 8),
                "rel_err_NLO": mp.nstr(th_s / asymp_nlo - 1, 8),
                "rel_err_NNLO": mp.nstr(th_s / asymp_nnlo - 1, 8),
                "digamma_rel_err": mp.nstr(dig_rel, 8),
                "digamma_err_over_th2": mp.nstr(dig_over_th2, 8),
                "monopole_antipode_ratio": mp.nstr(monopole_ratio, 12),
            }
        )
    # Check digamma_err_over_th2 approaches -1/12 = -0.08333... at xi = 0.99
    dig_coeff_99 = mp.mpf(nariai_rows[-1]["digamma_err_over_th2"])
    h.check(
        mod,
        "limit_near_nariai_cancellation_nnlo_and_digamma",
        nariai_ok and abs(dig_coeff_99 + mp.mpf(1) / 12) < mp.mpf("0.005"),
        {
            "pi2_over_6_cancelled": cancel_ok,
            "rel_err_NNLO_at_xi_0.99": nariai_rows[-1]["rel_err_NNLO"],
            "digamma_err_over_th2_at_xi_0.99": nariai_rows[-1]["digamma_err_over_th2"],
            "target_minus_1_over_12": mp.nstr(-mp.mpf(1) / 12, 8),
        },
    )

    # 1.8 Sfetsos hep-th/9408169 p. 15 benchmark: mu = 1
    xi_sf = (mp.sqrt(3) - 1) / 2
    mu_sf = mu_cosmo(xi_sf)
    nu_sf = nu_from_mu(mu_sf)
    th_sf_rad = find_theta_star(xi_sf)
    th_sf_deg = th_sf_rad * 180 / mp.pi
    z_sf = mp.cos(th_sf_rad)
    s_ser = -1 / mu_sf - 1 - mp.log((1 - z_sf) / 2)
    P0, P1 = mp.mpf(1), z_sf
    for l_idx in range(1, 2501):
        Pl = P1 if l_idx == 1 else ((2 * l_idx - 1) * z_sf * P1 - (l_idx - 1) * P0) / l_idx
        if l_idx >= 2:
            P0, P1 = P1, Pl
        s_ser += (2 * l_idx + 1) * Pl * mu_sf / (l_idx * (l_idx + 1) * (l_idx * (l_idx + 1) - mu_sf))
    G_ser_sf = s_ser / (4 * mp.pi)
    sf_comparison_residual_deg = abs(th_sf_deg - mp.mpf("61.59"))
    h.check(
        mod,
        "sfetsos_mu1_benchmark_50digit",
        abs(mu_sf - 1) < mp.mpf("1e-60")
        and abs(G_cosmo_z(mu_sf, z_sf)) < mp.mpf("1e-55")
        and abs(G_ser_sf) < mp.mpf("1e-10")
        and sf_comparison_residual_deg < mp.mpf("0.015"),
        {
            "xi_mu1": mp.nstr(xi_sf, 20),
            "nu_mu1": mp.nstr(nu_sf, 20),
            "theta_star_exact_deg": mp.nstr(th_sf_deg, 25),
            "series_check_at_root": mp.nstr(abs(G_ser_sf), 6),
            "comparison_residual_vs_61.59deg": mp.nstr(sf_comparison_residual_deg, 6),
        },
    )

    # 1.9 dS_3 conical crossover contrast (2607.13665 App. C.2 Eqs. (C.30)-(C.31), A11)
    ds3_ok = True
    ds3_summary = []
    for alpha_frac in [mp.mpf("1.75"), mp.mpf("1.5"), mp.mpf("1.1"), mp.mpf("1.0"), mp.mpf("0.8"), mp.mpf("0.5")]:
        alpha = alpha_frac * mp.pi
        g0 = -mp.cos(alpha / 2) / (2 * mp.sin(alpha / 2))
        if alpha > mp.pi:
            dphi_star = (alpha - mp.pi) / 2
            g_at_star = -mp.cos(dphi_star - alpha / 2) / (2 * mp.sin(alpha / 2))
            if not (g0 > 0 and abs(g_at_star) < mp.mpf("1e-55")):
                ds3_ok = False
            ds3_summary.append(
                {"alpha_over_pi": str(alpha_frac), "dphi_star_rad": mp.nstr(dphi_star, 15), "cap_exists": True}
            )
        else:
            samples = [-mp.cos(k * alpha / 20 - alpha / 2) / (2 * mp.sin(alpha / 2)) for k in range(11)]
            if not all(v <= mp.mpf("1e-55") for v in samples):
                ds3_ok = False
            ds3_summary.append({"alpha_over_pi": str(alpha_frac), "dphi_star_rad": "0 (absent)", "cap_exists": False})
    h.check(
        mod,
        "ds3_conical_crossover_dimensional_contrast",
        ds3_ok,
        {"critical_alpha": "pi", "ds3_cap_vanishes_for_alpha_le_pi": ds3_ok},
    )

    # 1.10 Full 19-point Phase-Diagram Table 1 (xi in [0.01, 0.99], including exact mu = 1)
    xi_grid_19 = [
        mp.mpf("0.01"), mp.mpf("0.02"), mp.mpf("0.05"), mp.mpf("0.10"),
        mp.mpf("0.15"), mp.mpf("0.20"), mp.mpf("0.25"), mp.mpf("0.30"),
        xi_sf,
        mp.mpf("0.40"), mp.mpf("0.50"), mp.mpf("0.60"), mp.mpf("0.70"),
        mp.mpf("0.75"), mp.mpf("0.80"), mp.mpf("0.85"), mp.mpf("0.90"),
        mp.mpf("0.95"), mp.mpf("0.99"),
    ]
    table1: List[Dict[str, Any]] = []
    prev_th = mp.pi / 2
    t1_strictly_mono = True
    for xi in xi_grid_19:
        mu = mu_cosmo(xi)
        mub = mu_bh(xi)
        nu = nu_from_mu(mu)
        th_rad = find_theta_star(xi)
        th_deg = th_rad * 180 / mp.pi
        if not (0 < th_rad < prev_th):
            t1_strictly_mono = False
        prev_th = th_rad
        g_anti = G_cosmo_z(mu, mp.mpf("-1"))
        kb_over_kc = (-mub / xi) / mu
        th_nariai_asymp = (2 / mp.sqrt(mp.e)) * mp.exp(-1 / (2 * mu))
        table1.append(
            {
                "xi": mp.nstr(xi, 12),
                "mu": mp.nstr(mu, 14),
                "mu_b": mp.nstr(mub, 14),
                "nu": mp.nstr(nu, 14),
                "theta_star_rad": mp.nstr(th_rad, 16),
                "theta_star_deg": mp.nstr(th_deg, 16),
                "theta_nariai_asymp_rad": mp.nstr(th_nariai_asymp, 12),
                "G_mu_antipode": mp.nstr(g_anti, 14),
                "kappa_b_over_kappa_c": mp.nstr(kb_over_kc, 12),
            }
        )
    h.check(
        mod,
        "table1_19pt_phase_diagram_strict_monotonicity",
        len(table1) == 19 and t1_strictly_mono,
        {
            "points": len(table1),
            "theta_star_xi_0.01_deg": mp.nstr(mp.mpf(table1[0]["theta_star_deg"]), 10),
            "theta_star_xi_0.99_rad": mp.nstr(mp.mpf(table1[-1]["theta_star_rad"]), 10),
        },
    )

    results["projection_table_xi_0.5"] = proj_table_cosmo
    results["bh_horizon_checks"] = bh_checks
    results["recoil_limit"] = recoil_rows
    results["nariai_limit"] = nariai_rows
    results["ds3_contrast"] = ds3_summary
    results["table1_phase_diagram_19pt"] = table1
    return results


# =============================================================================
# MODULE 2: M2_Operator_Smearing_and_SO3
# =============================================================================

def vmf_Q_spectral(mu: mp.mpf, kA: mp.mpf, kB: mp.mpf, th12: mp.mpf, Lmax: int = 128) -> mp.mpf:
    """Exact spectral bilinear form Q_mu(F_A, F_B) for L^1-normalized von Mises-Fisher densities."""
    z = mp.cos(th12)
    i0A = mp.besseli(mp.mpf("0.5"), kA)
    i0B = i0A if kA == kB else mp.besseli(mp.mpf("0.5"), kB)
    P0 = mp.mpf(1)
    P1 = z
    s = -1 / mu
    for l_idx in range(1, Lmax + 1):
        Pl = P1 if l_idx == 1 else ((2 * l_idx - 1) * z * P1 - (l_idx - 1) * P0) / l_idx
        if l_idx >= 2:
            P0, P1 = P1, Pl
        rA = mp.besseli(l_idx + mp.mpf("0.5"), kA) / i0A
        rB = rA if kA == kB else mp.besseli(l_idx + mp.mpf("0.5"), kB) / i0B
        s += (2 * l_idx + 1) * rA * rB * Pl / (l_idx * (l_idx + 1) - mu)
    return s / (4 * mp.pi)


def sharp_cap_Q_spectral(mu: mp.mpf, alpha_cap: mp.mpf, th12: mp.mpf, Lmax: int = 128) -> mp.mpf:
    """Exact spectral bilinear form Q_mu(F_A, F_B) for L^1-normalized sharp spherical-cap indicators."""
    ca = mp.cos(alpha_cap)
    z = mp.cos(th12)
    Pa = [mp.mpf(1), ca]
    for l_idx in range(2, Lmax + 2):
        Pa.append(((2 * l_idx - 1) * ca * Pa[-1] - (l_idx - 1) * Pa[-2]) / l_idx)
    P0 = mp.mpf(1)
    P1 = z
    s = -1 / mu
    for l_idx in range(1, Lmax + 1):
        Pl = P1 if l_idx == 1 else ((2 * l_idx - 1) * z * P1 - (l_idx - 1) * P0) / l_idx
        if l_idx >= 2:
            P0, P1 = P1, Pl
        cl = (Pa[l_idx - 1] - Pa[l_idx + 1]) / ((2 * l_idx + 1) * (1 - ca))
        s += (2 * l_idx + 1) * (cl * cl) * Pl / (l_idx * (l_idx + 1) - mu)
    return s / (4 * mp.pi)


def run_m2(h: VerificationHarness) -> Dict[str, Any]:
    mod = "M2_Operator_Smearing_and_SO3"
    h.log(f"\n=== {mod} ===")
    mp.mp.dps = 45
    results: Dict[str, Any] = {}

    # 2.1 Sobolev operator-norm hierarchy M_{L^2} <= M_{H^{-1/2}} <= M_{H^{-1}} (A12)
    norm_rows = []
    norm_ok = True
    for mu_s in ["0.2", "0.5", "1.0", "1.5"]:
        mu = mp.mpf(mu_s)
        m_L2 = max(1 / mu, 1 / (2 - mu))
        m_Hm12 = max(1 / mu, mp.sqrt(3) / (2 - mu))
        m_Hm1 = max(1 / mu, 3 / (2 - mu))
        sup_L2 = max(1 / abs(l * (l + 1) - mu) for l in range(51))
        sup_Hm12 = max(mp.sqrt(1 + l * (l + 1)) / abs(l * (l + 1) - mu) for l in range(51))
        sup_Hm1 = max((1 + l * (l + 1)) / abs(l * (l + 1) - mu) for l in range(51))
        if not (
            abs(m_L2 - sup_L2) < mp.mpf("1e-38")
            and abs(m_Hm12 - sup_Hm12) < mp.mpf("1e-38")
            and abs(m_Hm1 - sup_Hm1) < mp.mpf("1e-38")
            and m_L2 <= m_Hm12 <= m_Hm1
        ):
            norm_ok = False
        norm_rows.append(
            {
                "mu": mu_s,
                "M_L2": mp.nstr(m_L2, 10),
                "M_H_minus_1_2": mp.nstr(m_Hm12, 10),
                "M_H_minus_1": mp.nstr(m_Hm1, 10),
            }
        )
    h.check(
        mod,
        "sobolev_operator_norm_hierarchy",
        norm_ok,
        {
            "mu_1.0_M_L2": norm_rows[2]["M_L2"],
            "mu_1.0_M_Hm12": norm_rows[2]["M_H_minus_1_2"],
            "mu_1.0_M_Hm1": norm_rows[2]["M_H_minus_1"],
        },
    )

    # 2.2 Sharp spherical-cap H^1 divergence vs smooth vMF super-exponential regularity (A2 & A12)
    alpha_cap = mp.mpf("0.3")
    ca = mp.cos(alpha_cap)
    Lmax_cap = 200
    Pa = [mp.mpf(1), ca]
    for l in range(2, Lmax_cap + 2):
        Pa.append(((2 * l - 1) * ca * Pa[-1] - (l - 1) * Pa[-2]) / l)
    c2_cap = [1 / (4 * mp.pi)]
    for l in range(1, Lmax_cap + 1):
        rl = (Pa[l - 1] - Pa[l + 1]) / ((2 * l + 1) * (1 - ca))
        c2_cap.append(((2 * l + 1) / (4 * mp.pi)) * rl * rl)

    kap_vmf = 1 / (alpha_cap * alpha_cap)
    i0_vmf = mp.besseli(mp.mpf("0.5"), kap_vmf)
    c2_vmf = [1 / (4 * mp.pi)]
    for l in range(1, Lmax_cap + 1):
        rl = mp.besseli(l + mp.mpf("0.5"), kap_vmf) / i0_vmf
        c2_vmf.append(((2 * l + 1) / (4 * mp.pi)) * rl * rl)

    l2_exact_cap = 1 / (2 * mp.pi * (1 - ca))
    l2_sum_100 = mp.fsum(c2_cap[:101])
    l2_sum_200 = mp.fsum(c2_cap[:201])
    h1_cap_100 = mp.fsum((1 + l * (l + 1)) * c2_cap[l] for l in range(101))
    h1_cap_200 = mp.fsum((1 + l * (l + 1)) * c2_cap[l] for l in range(201))
    h1_vmf_100 = mp.fsum((1 + l * (l + 1)) * c2_vmf[l] for l in range(101))
    h1_vmf_200 = mp.fsum((1 + l * (l + 1)) * c2_vmf[l] for l in range(201))
    mu_05 = mu_cosmo(mp.mpf("0.5"))
    Q_cap_100 = mp.fsum(c2_cap[l] / (l * (l + 1) - mu_05) for l in range(101))
    Q_cap_200 = mp.fsum(c2_cap[l] / (l * (l + 1) - mu_05) for l in range(201))
    cap_reg_ok = (
        abs(l2_sum_200 - l2_exact_cap) < abs(l2_sum_100 - l2_exact_cap)
        and h1_cap_200 > mp.mpf("1.8") * h1_cap_100
        and abs(h1_vmf_200 - h1_vmf_100) < mp.mpf("1e-35")
        and abs(Q_cap_200 - Q_cap_100) < mp.mpf("1e-5")
    )
    h.check(
        mod,
        "sharp_cap_H1_divergence_vs_vmf_smoothness",
        cap_reg_ok,
        {
            "sharp_cap_H1_ratio_200_over_100": mp.nstr(h1_cap_200 / h1_cap_100, 6),
            "vmf_H1_diff_100_200": mp.nstr(abs(h1_vmf_200 - h1_vmf_100), 6),
            "sharp_cap_Q_mu_diff_100_200": mp.nstr(abs(Q_cap_200 - Q_cap_100), 6),
        },
    )

    # 2.3 Independent spatial quadrature cross-check of Q_mu(F_A, F_B) vs spectral sum
    xi_test = mp.mpf("0.5")
    mu_test = mu_cosmo(xi_test)
    nu_test = nu_from_mu(mu_test)
    k_chk = mp.mpf("4.0")
    q_spec_pi = vmf_Q_spectral(mu_test, k_chk, k_chk, mp.pi, Lmax=128)
    n_z = 36
    n_phi = 36
    zs_np, wz_np = np.polynomial.legendre.leggauss(n_z)
    phis_np = np.linspace(0.0, np.pi, n_phi, endpoint=False) + np.pi / (2.0 * n_phi)
    w_phi = 1.0 / n_phi
    nu_f = float(nu_test)
    sin_pinu = math.sin(math.pi * nu_f)
    k_f = float(k_chk)
    norm_f = k_f / (2.0 * math.sinh(k_f))
    z1 = zs_np[:, None, None]
    z2 = zs_np[None, :, None]
    s1 = np.sqrt(1.0 - z1 * z1)
    s2 = np.sqrt(1.0 - z2 * z2)
    cphi = np.cos(phis_np)[None, None, :]
    w_dot = np.clip(z1 * z2 + s1 * s2 * cphi, -1.0, 1.0 - 1e-15)
    p_nu_vals = special.hyp2f1(-nu_f, nu_f + 1.0, 1.0, 0.5 * (1.0 + w_dot))
    G_grid = -p_nu_vals / (4.0 * sin_pinu)
    fA_w = norm_f * np.exp(k_f * zs_np) * wz_np
    fB_w = norm_f * np.exp(-k_f * zs_np) * wz_np
    q_quad_pi = float(np.einsum("i,j,ijk->", fA_w, fB_w, G_grid) * w_phi)
    quad_res = abs(q_quad_pi - float(q_spec_pi))
    h.check(
        mod,
        "spatial_quadrature_vs_spectral_vmf",
        quad_res < 1e-4,
        {
            "Q_spectral": mp.nstr(q_spec_pi, 14),
            "Q_spatial_3d": f"{q_quad_pi:.10f}",
            "residual": f"{quad_res:.3e}",
        },
    )

    # 2.4 H^{-1/2}(S^2) convergence as L_max grows (32 -> 64 -> 128) for both vMF and sharp caps
    conv_vmf = {L: vmf_Q_spectral(mu_test, mp.mpf(25), mp.mpf(25), mp.mpf("0.25"), Lmax=L) for L in [32, 64, 128]}
    diff_vmf_32_64 = abs(conv_vmf[64] - conv_vmf[32])
    diff_vmf_64_128 = abs(conv_vmf[128] - conv_vmf[64])
    conv_sharp = {L: sharp_cap_Q_spectral(mu_test, mp.mpf("0.2"), mp.mpf("0.0"), Lmax=L) for L in [32, 64, 128]}
    diff_sh_32_64 = abs(conv_sharp[64] - conv_sharp[32])
    diff_sh_64_128 = abs(conv_sharp[128] - conv_sharp[64])
    h.check(
        mod,
        "H_minus_half_truncation_convergence_32_64_128",
        diff_vmf_64_128 < diff_vmf_32_64
        and diff_vmf_64_128 < mp.mpf("1e-35")
        and diff_sh_64_128 < diff_sh_32_64
        and diff_sh_64_128 < mp.mpf("1e-4"),
        {
            "vmf_diff_32_64": mp.nstr(diff_vmf_32_64, 6),
            "vmf_diff_64_128": mp.nstr(diff_vmf_64_128, 6),
            "sharp_diff_32_64": mp.nstr(diff_sh_32_64, 6),
            "sharp_diff_64_128": mp.nstr(diff_sh_64_128, 6),
        },
    )

    # 2.5 Strict positivity in uniform scrambling cap vs strict negativity in separated anti-scrambling zone
    cap_checks = []
    cap_sign_ok = True
    for xi_str in ["0.2", "0.5", "0.8"]:
        xi = mp.mpf(xi_str)
        mu = mu_cosmo(xi)
        th_s = find_theta_star(xi)
        alpha_c = th_s / 5
        th_in = mp.mpf("0.4") * th_s
        th_out = min(mp.pi, th_s + mp.mpf("0.6") * th_s)
        q_sharp_in = sharp_cap_Q_spectral(mu, alpha_c, th_in, Lmax=128)
        q_sharp_out = sharp_cap_Q_spectral(mu, alpha_c, th_out, Lmax=128)
        k_narrow = min(mp.mpf("200"), 8 / (alpha_c * alpha_c))
        q_vmf_in = vmf_Q_spectral(mu, k_narrow, k_narrow, th_in, Lmax=128)
        q_vmf_out = vmf_Q_spectral(mu, k_narrow, k_narrow, th_out, Lmax=128)
        if not (q_sharp_in > 0 and q_sharp_out < 0 and q_vmf_in > 0 and q_vmf_out < 0):
            cap_sign_ok = False
        cap_checks.append(
            {
                "xi": xi_str,
                "theta_star_deg": mp.nstr(th_s * 180 / mp.pi, 8),
                "Q_sharp_in": mp.nstr(q_sharp_in, 10),
                "Q_sharp_out": mp.nstr(q_sharp_out, 10),
                "Q_vmf_in": mp.nstr(q_vmf_in, 10),
                "Q_vmf_out": mp.nstr(q_vmf_out, 10),
            }
        )
    h.check(
        mod,
        "uniform_scrambling_cap_vs_antiscrambling_zone",
        cap_sign_ok,
        {"xi_tested": "0.2, 0.5, 0.8", "all_signs_strict": cap_sign_ok},
    )

    # 2.6 Smeared crossover angle Theta_*^{sm}(xi, sigma_Omega) & critical concentration kappa_crit(xi)
    smear_map = []
    smear_ok = True
    for xi_str in ["0.2", "0.5", "0.75"]:
        xi = mp.mpf(xi_str)
        mu = mu_cosmo(xi)
        th_s = find_theta_star(xi)
        k_lo, k_hi = mp.mpf("0.1"), mp.mpf("500.0")
        while vmf_Q_spectral(mu, k_hi, k_hi, mp.mpf(0), Lmax=128) <= 0:
            k_hi *= 2
        k_crit = mp.findroot(lambda k: vmf_Q_spectral(mu, k, k, mp.mpf(0), Lmax=128), (k_lo, k_hi), solver="anderson")
        row: Dict[str, Any] = {
            "xi": xi_str,
            "theta_star_bare_deg": mp.nstr(th_s * 180 / mp.pi, 10),
            "kappa_crit": mp.nstr(k_crit, 10),
            "sigma_crit_rad": mp.nstr(1 / mp.sqrt(k_crit), 10),
            "smeared_crossovers": [],
        }
        prev_sm = mp.mpf(0)
        for k_ang in [mp.mpf("20"), mp.mpf("50"), mp.mpf("150")]:
            sigma_om = 1 / mp.sqrt(k_ang)
            q0 = vmf_Q_spectral(mu, k_ang, k_ang, mp.mpf(0), Lmax=128)
            if q0 > 0:
                th_sm = mp.findroot(
                    lambda th: vmf_Q_spectral(mu, k_ang, k_ang, th, Lmax=128),
                    (mp.mpf(0), mp.pi),
                    solver="anderson",
                )
                if prev_sm > 0 and not (th_sm > prev_sm - mp.mpf("0.1")):
                    smear_ok = False
                prev_sm = th_sm
                row["smeared_crossovers"].append(
                    {
                        "kappa_ang": str(int(k_ang)),
                        "sigma_Omega_rad": mp.nstr(sigma_om, 8),
                        "theta_sm_deg": mp.nstr(th_sm * 180 / mp.pi, 10),
                        "Q_at_zero": mp.nstr(q0, 10),
                    }
                )
            else:
                row["smeared_crossovers"].append(
                    {
                        "kappa_ang": str(int(k_ang)),
                        "sigma_Omega_rad": mp.nstr(sigma_om, 8),
                        "theta_sm_deg": "none (anti-scrambling everywhere)",
                        "Q_at_zero": mp.nstr(q0, 10),
                    }
                )
        smear_map.append(row)
    h.check(
        mod,
        "smeared_crossover_angle_and_kappa_crit",
        smear_ok and len(smear_map) == 3,
        {
            "kappa_crit_xi_0.2": smear_map[0]["kappa_crit"],
            "kappa_crit_xi_0.5": smear_map[1]["kappa_crit"],
            "kappa_crit_xi_0.75": smear_map[2]["kappa_crit"],
        },
    )

    # 2.7 Mixed-sign wavepacket threshold & SO(3) Haar average -1/(4*pi*mu)
    xi_w = mp.mpf("0.5")
    mu_w = mu_cosmo(xi_w)
    c00 = mp.mpf("1.0")
    c20 = mp.mpf("0.5")
    c10_crit = mp.sqrt((2 - mu_w) * (c00 ** 2 / mu_w - c20 ** 2 / (6 - mu_w)))

    def Q_diag_wavepacket(c10_val: mp.mpf) -> mp.mpf:
        return -(c00 ** 2) / mu_w + (c10_val ** 2) / (2 - mu_w) + (c20 ** 2) / (6 - mu_w)

    q_at_crit = Q_diag_wavepacket(c10_crit)
    q_above = Q_diag_wavepacket(c10_crit * mp.mpf("1.05"))
    q_below = Q_diag_wavepacket(c10_crit * mp.mpf("0.95"))
    so3_ok = True
    so3_max_res = mp.mpf(0)
    for xi_str in ["0.05", "0.25", "0.5", "0.75", "0.95"]:
        xi = mp.mpf(xi_str)
        mu = mu_cosmo(xi)
        nu = nu_from_mu(mu)
        haar_avg = mp.quad(lambda v: -mp.legendre(nu, -1 + 2 * v) / (4 * mp.sin(mp.pi * nu)), [0, 1])
        exact_avg = -1 / (4 * mp.pi * mu)
        res = abs(haar_avg - exact_avg)
        if res > so3_max_res:
            so3_max_res = res
        x0 = -1 / mu
        x_higher = [1 / (l_idx * (l_idx + 1) - mu) for l_idx in range(1, 8)]
        if not (x0 < 0 and all(xl > 0 for xl in x_higher)):
            so3_ok = False
    h.check(
        mod,
        "mixed_sign_threshold_and_SO3_multipole_split",
        abs(q_at_crit) < mp.mpf("1e-42") and q_above > 0 and q_below < 0 and so3_ok and so3_max_res < mp.mpf("1e-42"),
        {
            "c10_crit_xi_0.5": mp.nstr(c10_crit, 14),
            "Q_at_crit": mp.nstr(q_at_crit, 6),
            "SO3_haar_avg_residual": mp.nstr(so3_max_res, 6),
            "x0_neg_xl_pos_all_xi": so3_ok,
        },
    )

    results["sobolev_operator_norms"] = norm_rows
    results["sharp_cap_vs_vmf_regularity"] = {
        "sharp_cap_H0_exact": mp.nstr(l2_exact_cap, 12),
        "sharp_cap_H1_L100": mp.nstr(h1_cap_100, 10),
        "sharp_cap_H1_L200": mp.nstr(h1_cap_200, 10),
        "vmf_H1_L100": mp.nstr(h1_vmf_100, 12),
        "vmf_H1_diff_100_200": mp.nstr(abs(h1_vmf_200 - h1_vmf_100), 6),
    }
    results["cap_sign_checks"] = cap_checks
    results["smeared_crossover_map"] = smear_map
    return results


# =============================================================================
# Core Exact Trace-Defect Evaluators (M3 & M4)
# =============================================================================

def trap_J_precomp(a: mp.mpf, h_min: mp.mpf = mp.mpf("0.5")) -> Tuple[mp.mpf, List[mp.mpf], List[mp.mpf]]:
    """Precompute trapezoidal quadrature nodes for J_h(k; a) at current mp.dps."""
    target_exp = mp.mpf(mp.mp.dps) * mp.log(10) + 12
    h_t = min(2 * mp.pi ** 2 / target_exp, mp.mpf("0.45") / mp.sqrt(a))
    tmax = (-h_min + mp.sqrt(h_min * h_min + 2 * a * target_exp)) / a + mp.mpf("1.0")
    Nt = int(mp.ceil(tmax / h_t))
    ts = [j * h_t for j in range(Nt + 1)]
    ws = [h_t * (mp.mpf("0.5") if j == 0 else mp.mpf(1)) * mp.exp(-a * t * t / 2) for j, t in enumerate(ts)]
    log2c = [mp.log(2 * mp.cosh(t / 2)) for t in ts]
    pref = 2 * mp.sqrt(a / (2 * mp.pi))
    return pref, ws, log2c


def eval_J_h(precomp: Tuple[mp.mpf, List[mp.mpf], List[mp.mpf]], h_dim: mp.mpf, k: mp.mpc) -> mp.mpc:
    pref, ws, log2c = precomp
    z = 2 * h_dim - 1j * k
    return pref * mp.gamma(z) * mp.fsum(w * mp.exp(-z * lc) for w, lc in zip(ws, log2c))


def gaussian_R_tr_1d(
    a: mp.mpf,
    x_abs: mp.mpf,
    hA: mp.mpf = mp.mpf("0.5"),
    hB: mp.mpf = mp.mpf("0.5"),
    precomp: Tuple[mp.mpf, List[mp.mpf], List[mp.mpf]] | None = None,
) -> mp.mpc:
    """Exact 1D normalized trace defect R_Tr(x; a) shifted onto the exact Lambert-W saddle contour."""
    h_min = min(hA, hB)
    p = precomp if precomp is not None else trap_J_precomp(a, h_min=h_min)
    J0A = eval_J_h(p, hA, mp.mpc(0))
    J0B = J0A if hA == hB else eval_J_h(p, hB, mp.mpc(0))

    # Optimal pole-free upper-half-plane saddle contour eta_* = 4 * a * W_0(1 / (a * |x|))
    eta = mp.re(4 * a * mp.lambertw(1 / (a * x_abs)))

    target_exp = mp.mpf(mp.mp.dps) * mp.log(10) + 12
    dist_pole = eta + 2 * h_min
    sigma_k = 1 / mp.sqrt(1 / (4 * a) + 1 / max(eta, mp.mpf("1e-6")))
    h_s = min(mp.mpf("0.22"), 2 * mp.pi * dist_pole / target_exp, mp.mpf("0.28") * sigma_k)
    smax = min(
        -2 * mp.pi * a + mp.sqrt((2 * mp.pi * a) ** 2 + 8 * a * target_exp) + mp.mpf("2.5") * sigma_k,
        2 * target_exp / mp.pi + mp.mpf("8.0"),
    )
    Ns = int(mp.ceil(smax / h_s))

    tot = mp.mpc(0)
    for j in range(Ns + 1):
        s = j * h_s
        k = s + 1j * eta
        w = h_s * (mp.mpf("0.5") if j == 0 else mp.mpf(1))
        JA = eval_J_h(p, hA, k)
        JB = JA if hA == hB else eval_J_h(p, hB, k)
        val = mp.exp(-k * k / (8 * a)) * (JA / J0A) * (JB / J0B) * (x_abs ** (-1j * k)) / mp.gamma(1 - 1j * k)
        tot += w * val
    return -1j * 2 * mp.re(tot)


def eval_R_Tr_direct_u_50d(x_abs: mp.mpf, a: mp.mpf, hA: mp.mpf = mp.mpf("0.5"), hB: mp.mpf = mp.mpf("0.5"), dps: int = 48) -> mp.mpc:
    """Independent direct u-integral evaluator of R_Tr(x; a) on the Lambert-W saddle contour."""
    with mp.workdps(dps + 12):
        x_abs = mp.mpf(x_abs)
        a = mp.mpf(a)
        hA = mp.mpf(hA)
        hB = mp.mpf(hB)
        eta = mp.re(4 * a * mp.lambertw(1 / (a * x_abs)))
        target = mp.mpf(dps) * mp.log(10) + 14

        def eval_I0(h_v: mp.mpf) -> mp.mpf:
            h_u0 = min(mp.mpf("0.25"), 2 * mp.pi * (2 * h_v) / target, mp.mpf("0.35") * mp.sqrt(8 * a))
            um0 = min(-2 * mp.pi * a + mp.sqrt((2 * mp.pi * a) ** 2 + 8 * a * target) + 4, 2 * target / mp.pi + 6)
            Nu0 = int(mp.ceil(um0 / h_u0))
            return mp.fsum(
                h_u0 * (mp.mpf("0.5") if j == 0 else mp.mpf(1))
                * mp.exp(-((j * h_u0) ** 2) / (8 * a))
                * abs(mp.gamma(h_v + 1j * (j * h_u0) / 2)) ** 2
                for j in range(Nu0 + 1)
            ) / mp.pi

        IA0 = eval_I0(hA)
        IB0 = IA0 if hA == hB else eval_I0(hB)
        strip_A = 2 * min(hA, hB) + eta
        h_u = min(mp.mpf("0.25"), 2 * mp.pi * strip_A / target, mp.mpf("0.35") * mp.sqrt(8 * a))
        umax = min(-2 * mp.pi * a + mp.sqrt((2 * mp.pi * a) ** 2 + 8 * a * target) + 4, 2 * target / mp.pi + 6)
        Nu = int(mp.ceil(umax / h_u))
        us = [j * h_u for j in range(Nu + 1)]
        wus = [h_u * (mp.mpf("0.5") if j == 0 else mp.mpf(1)) * mp.exp(-(u * u) / (8 * a)) / mp.pi for j, u in enumerate(us)]

        sigma_k = 1 / mp.sqrt(1 / (4 * a) + 1 / max(eta, mp.mpf("1e-6")))
        h_k = min(mp.mpf("0.2"), 2 * mp.pi * strip_A / target, mp.mpf("0.25") * sigma_k)
        kmax = min(-2 * mp.pi * a + mp.sqrt((2 * mp.pi * a) ** 2 + 8 * a * target) + 3 * sigma_k, 2 * target / mp.pi + 8)
        Nk = int(mp.ceil(kmax / h_k))
        tot = mp.mpc(0)
        for j in range(Nk + 1):
            k = j * h_k + 1j * eta
            wk = h_k * (mp.mpf("0.5") if j == 0 else mp.mpf(1))
            IAk = mp.fsum(wu * mp.gamma(hA - 1j * (k - u) / 2) * mp.gamma(hA - 1j * (k + u) / 2) for u, wu in zip(us, wus))
            IBk = IAk if hA == hB else mp.fsum(wu * mp.gamma(hB - 1j * (k - u) / 2) * mp.gamma(hB - 1j * (k + u) / 2) for u, wu in zip(us, wus))
            tot += wk * mp.exp(-(k * k) / (8 * a)) * (IAk / IA0) * (IBk / IB0) * (x_abs ** (-1j * k)) / mp.gamma(1 - 1j * k)
        out = -2j * mp.re(tot)
    return +out


def barnes_floor_closed(x_abs: mp.mpf, hA: mp.mpf = mp.mpf("0.5"), hB: mp.mpf = mp.mpf("0.5")) -> mp.mpc:
    """Exact sharp-time a -> inf instanton limit via Tricomi U (Theorem 4.2(1))."""
    u = mp.mpf(4) / x_abs
    a1 = 2 * hA
    a2 = 2 * hB
    val = (u ** a1) * mp.exp(-u) * mp.hyperu(1 - a2, 1 + a1 - a2, u) / (mp.gamma(a1) * mp.gamma(a2))
    return -2 * mp.pi * 1j * val


def barnes_floor_whittaker(x_abs: mp.mpf, hA: mp.mpf = mp.mpf("0.5"), hB: mp.mpf = mp.mpf("0.5")) -> mp.mpc:
    """Equivalent Whittaker W closed form of the sharp-time a -> inf instanton limit."""
    u = mp.mpf(4) / x_abs
    kap = hA + hB - mp.mpf("0.5")
    mu_w = hA - hB
    val = (u ** kap) * mp.exp(-u / 2) * mp.whitw(kap, mu_w, u) / (mp.gamma(2 * hA) * mp.gamma(2 * hB))
    return -2 * mp.pi * 1j * val


def direct_E_hankel_delta_tr(
    Es: List[mp.mpf],
    ws_gtilde: List[mp.mpf],
    x_abs: mp.mpf,
    h_dim: mp.mpf = mp.mpf("0.5"),
    mu_h: mp.mpf = mp.mpf("3.0"),
    h_u: mp.mpf = mp.mpf("0.052"),
    tmax_u: mp.mpf = mp.mpf("4.60"),
    B_precomp: List[List[mp.mpc]] | None = None,
) -> mp.mpc:
    """Direct energy-basis (E_1, E_2, E_3, E_4) Delta_Tr(g) via Weideman-Trefethen Hankel contour."""
    N = len(Es)
    if B_precomp is None:
        sw = [mp.sqrt(w) for w in ws_gtilde]
        B = [[sw[j] * sw[k] * mp.gamma(h_dim - 1j * (Es[j] - Es[k])) for k in range(N)] for j in range(N)]
    else:
        B = B_precomp

    def eval_What(lz: mp.mpc) -> mp.mpc:
        dp = [mp.exp(1j * E * lz) for E in Es]
        dm = [1 / v for v in dp]
        tr = mp.mpc(0)
        for j in range(N):
            Bj = B[j]
            row_j = [b * d for b, d in zip(Bj, dm)]
            mjj = mp.fdot(row_j, Bj)
            tr += dp[j] * dp[j] * mjj * mjj
            dpj2 = 2 * dp[j]
            for l_idx in range(j + 1, N):
                mjl = mp.fdot(row_j, B[l_idx])
                tr += dpj2 * dp[l_idx] * mjl * mjl
        return tr

    alpha_h = mp.pi / 4
    Nu = int(mp.ceil(tmax_u / h_u))
    tot_H = mp.mpc(0)
    for j in range(Nu + 1):
        t = j * h_u
        w = h_u * (mp.mpf("0.5") if j == 0 else mp.mpf(1))
        u = mu_h * (1 + mp.sin(1j * t - alpha_h))
        du = 1j * mu_h * mp.cos(1j * t - alpha_h)
        lz = mp.log(u / x_abs)
        tot_H += w * (du / u) * mp.exp(u) * eval_What(lz)
    return -2j * mp.im(tot_H)


def direct_E_zero_shock_uniform(gtilde_vals: List[mp.mpf], h_E: mp.mpf) -> mp.mpf:
    """Exact O(N^2)-factorized direct energy-basis G1^{cr}(g)|_{x=0} on a uniform grid."""
    N = len(gtilde_vals)
    K_arr = [mp.pi / mp.cosh(mp.pi * d * h_E) for d in range(-(N - 1), N)]
    tot = mp.mpf(0)
    for d1 in range(-(N - 1), N):
        K1 = K_arr[d1 + (N - 1)]
        lo = max(0, -d1)
        hi = min(N, N - d1)
        v = [gtilde_vals[j] * gtilde_vals[j + d1] for j in range(lo, hi)]
        m = len(v)
        s_d1 = mp.fsum(
            v[a_idx] * v[b_idx] * K_arr[(b_idx - a_idx) + (N - 1)]
            for a_idx in range(m)
            for b_idx in range(m)
        )
        tot += K1 * s_d1
    return tot * (h_E ** 3) * (2 * mp.pi)


# =============================================================================
# MODULE 3: M3_Exact_Trace_Defect_and_LambertW
# =============================================================================

def run_m3(h: VerificationHarness) -> Dict[str, Any]:
    mod = "M3_Exact_Trace_Defect_and_LambertW"
    h.log(f"\n=== {mod} ===")
    results: Dict[str, Any] = {}

    # 3.1 Symbolic Hadamard map, Eq. (3.119)-(3.120) subtraction, E_bar factorization & Euler reflection
    E1, E2, E3, E4, E0 = sp.symbols("E1 E2 E3 E4 E0", real=True)
    a_pos = sp.Symbol("a_pos", positive=True)
    Ebar_s = sp.Symbol("Ebar_s", real=True)
    H_mat = sp.Matrix([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]])
    Ebar, k_s, k1_s, k2_s = H_mat * sp.Matrix([E1, E2, E3, E4])
    had_ok = (
        abs(H_mat.det()) == 16
        and H_mat.T * H_mat == 4 * sp.eye(4)
        and sp.expand((E1 - E0) ** 2 + (E2 - E0) ** 2 + (E3 - E0) ** 2 + (E4 - E0) ** 2
                      - ((Ebar - 4 * E0) ** 2 + k_s ** 2 + k1_s ** 2 + k2_s ** 2) / 4) == 0
        and sp.expand((E2 + E4) - (Ebar - k_s) / 2) == 0
        and sp.expand((-sp.pi * (E1 + E3) - sp.pi * k_s) - (-sp.pi * (E2 + E4) - 2 * sp.pi * k_s)) == 0
        and sp.expand((-sp.pi * (E1 + E3) + sp.pi * k_s) - (-sp.pi * (E2 + E4))) == 0
    )
    I_Ebar_sym = sp.simplify(
        sp.integrate(sp.exp(-(Ebar_s - 4 * E0) ** 2 / (8 * a_pos) - sp.pi * Ebar_s / 2), (Ebar_s, -sp.oo, sp.oo))
        / (2 * sp.pi)
    )
    expected_Ebar = sp.exp(-2 * sp.pi * E0) * sp.sqrt(2 * a_pos / sp.pi) * sp.exp(sp.pi ** 2 * a_pos / 2)
    ebar_sym_ok = sp.simplify(I_Ebar_sym - expected_Ebar) == 0

    mp.mp.dps = 45
    e_vals = [mp.mpf("0.37"), mp.mpf("-1.12"), mp.mpf("0.85"), mp.mpf("-0.41")]
    hA_t, hB_t, x_t = mp.mpf("0.75"), mp.mpf("1.25"), mp.mpf("0.33")

    def _G_pair(e1: mp.mpf, e2: mp.mpf, e3: mp.mpf, e4: mp.mpf) -> Tuple[mp.mpc, mp.mpc]:
        C = (
            mp.gamma(hB_t - 1j * (e1 - e2)) * mp.gamma(hA_t + 1j * (e2 - e3))
            * mp.gamma(hB_t - 1j * (e3 - e4)) * mp.gamma(hA_t + 1j * (e4 - e1))
            / (2 * mp.pi * mp.gamma(2 * hA_t) * mp.gamma(2 * hB_t))
        )
        kv = e1 - e2 + e3 - e4
        Fx = mp.gamma(1j * kv) * mp.exp(mp.pi * kv / 2) * (x_t ** (-1j * kv))
        return C * mp.exp(-mp.pi * (e2 + e4)) * Fx, C * mp.exp(-mp.pi * (e1 + e3)) * mp.exp(-mp.pi * kv) * Fx

    g1_pt, _ = _G_pair(*e_vals)
    _, g2_rev = _G_pair(e_vals[3], e_vals[2], e_vals[1], e_vals[0])
    pt_ah_err = abs(mp.conj(g1_pt) - g2_rev) / abs(g1_pt)
    kv_r = mp.mpf("1.73")
    euler_err = abs(2 * mp.sinh(mp.pi * kv_r) * mp.gamma(1j * kv_r) - (-2 * mp.pi * 1j / mp.gamma(1 - 1j * kv_r)))
    h.check(
        mod,
        "symbolic_hadamard_subtraction_and_Ebar_factorization",
        had_ok and ebar_sym_ok and pt_ah_err < mp.mpf("1e-40") and euler_err < mp.mpf("1e-40"),
        {
            "det_H": 16,
            "Ebar_integral_exact": ebar_sym_ok,
            "pointwise_anti_herm_err": mp.nstr(pt_ah_err, 6),
            "euler_reflection_err": mp.nstr(euler_err, 6),
        },
    )

    # 3.2 Independent 40-digit direct (E1, E2, E3, E4) quadrature vs 1D (k, k1, k2) transform
    mp.mp.dps = 48
    a_dir = mp.mpf("0.005")
    x_dir = mp.mpf("0.5")
    R_1d_dir = gaussian_R_tr_1d(a_dir, x_dir)

    E_c = -mp.pi * a_dir / 2
    E_half = mp.sqrt(2 * a_dir * mp.mpf(104))
    N_dir = 83
    h_E = 2 * E_half / (N_dir - 1)
    Es_dir = [E_c - E_half + j * h_E for j in range(N_dir)]
    gt_dir = [mp.exp(-(E - E_c) ** 2 / (2 * a_dir)) for E in Es_dir]
    ws_dir = [h_E * g for g in gt_dir]

    Delta_dir = direct_E_hankel_delta_tr(Es_dir, ws_dir, x_dir, h_dim=mp.mpf("0.5"))
    G1_0_dir = direct_E_zero_shock_uniform(gt_dir, h_E)
    R_direct_4d = Delta_dir / G1_0_dir
    res_4d_vs_1d = abs(R_direct_4d - R_1d_dir)

    h.check(
        mod,
        "direct_E1E2E3E4_vs_1D_transform_40digit",
        res_4d_vs_1d < mp.mpf("1e-38"),
        {
            "a": str(a_dir),
            "x_abs": str(x_dir),
            "N_E": N_dir,
            "Im_R_1D": mp.nstr(mp.im(R_1d_dir), 22),
            "Im_R_4D": mp.nstr(mp.im(R_direct_4d), 22),
            "residual": mp.nstr(res_4d_vs_1d, 8),
        },
    )

    # 3.3 Exact anti-Hermiticity Re(Delta_Tr) = 0, (G1^cr)^* = G2^cr, and E_bar factorization
    mp.mp.dps = 55
    a_ah = mp.mpf("0.5")
    x_ah = mp.mpf("0.5")
    p_ah = trap_J_precomp(a_ah)
    J0_ah = eval_J_h(p_ah, mp.mpf("0.5"), mp.mpc(0))
    eta0 = mp.mpf("0.5")
    h_s_ah = mp.mpf("0.028")
    smax_ah = mp.mpf("24.0")
    Ns_ah = int(mp.ceil(smax_ah / h_s_ah))
    G1_norm = mp.mpc(0)
    G2_norm = mp.mpc(0)
    for j in range(-Ns_ah, Ns_ah + 1):
        s = j * h_s_ah
        k = s - 1j * eta0
        Jk = eval_J_h(p_ah, mp.mpf("0.5"), k)
        base = (
            (h_s_ah / (2 * mp.pi))
            * mp.exp(-k * k / (8 * a_ah))
            * (Jk / J0_ah) ** 2
            * mp.gamma(1j * k)
            * (x_ah ** (-1j * k))
        )
        G1_norm += base * mp.exp(mp.pi * k)
        G2_norm += base * mp.exp(-mp.pi * k)
    conj_res = abs(mp.conj(G1_norm) - G2_norm)
    re_delta_res = abs(mp.re(G1_norm - G2_norm))
    R_1d_ah = gaussian_R_tr_1d(a_ah, x_ah, precomp=p_ah)
    diff_g1g2_vs_1d = abs((G1_norm - G2_norm) - R_1d_ah)

    E0_shift = mp.mpf("1.3")
    I_ebar_num = (1 / (2 * mp.pi)) * mp.quad(
        lambda u: mp.exp(-(u - 4 * E0_shift) ** 2 / (8 * a_ah) - mp.pi * u / 2), [-mp.inf, mp.inf]
    )
    I_ebar_exact = mp.exp(-2 * mp.pi * E0_shift) * mp.sqrt(2 * a_ah / mp.pi) * mp.exp(mp.pi ** 2 * a_ah / 2)
    ebar_res = abs(I_ebar_num - I_ebar_exact) / I_ebar_exact

    h.check(
        mod,
        "anti_hermiticity_conjugation_and_Ebar_factorization",
        re_delta_res < mp.mpf("1e-45")
        and conj_res < mp.mpf("1e-45")
        and diff_g1g2_vs_1d < mp.mpf("1e-42")
        and ebar_res < mp.mpf("1e-48"),
        {
            "Re_Delta_Tr": mp.nstr(re_delta_res, 8),
            "G1_conj_minus_G2": mp.nstr(conj_res, 8),
            "G1_minus_G2_vs_R_1D": mp.nstr(diff_g1g2_vs_1d, 8),
            "Ebar_factorization_rel_res": mp.nstr(ebar_res, 8),
        },
    )

    # 3.4 Sharp-time instanton limit, exact 1/a coefficient (z^2 - 5z + 3)/(8a), & |x|_c undershoot (A5)
    mp.mp.dps = 58
    x_bf = mp.mpf("0.5")
    floor_half = -2 * mp.pi * 1j * (4 / x_bf) * mp.exp(-4 / x_bf)
    floor_tricomi_half = barnes_floor_closed(x_bf, mp.mpf("0.5"), mp.mpf("0.5"))
    barnes_conv_rows = []
    prev_ratio = mp.mpf("1e9")
    barnes_mono_ok = True
    for a_val in [1, 4, 16, 64, 256]:
        a_mp = mp.mpf(a_val)
        R_val = gaussian_R_tr_1d(a_mp, x_bf)
        ratio = mp.im(R_val) / mp.im(floor_half)
        if not (1 < ratio < prev_ratio):
            barnes_mono_ok = False
        prev_ratio = ratio
        barnes_conv_rows.append(
            {
                "a": a_val,
                "Im_R_Tr": mp.nstr(mp.im(R_val), 25),
                "ratio_to_limit": mp.nstr(ratio, 15),
                "a_times_ratio_minus_1": mp.nstr(a_mp * (ratio - 1), 10),
            }
        )

    # Exact 1/a expansion C1(z) = (z^2 - 5z + 3)/8 and critical crossover |x|_c = 8/(5+sqrt(13)) (A5)
    z_crit = (5 + mp.sqrt(13)) / 2
    x_crit = 4 / z_crit
    undershoot_checks = []
    c1_ok = True
    for x_s in ["0.5", "1.0", "1.5"]:
        xv = mp.mpf(x_s)
        zv = 4 / xv
        c1_exact = (zv * zv - 5 * zv + 3) / 8
        lim_mag = 2 * mp.pi * zv * mp.exp(-zv)
        r64 = abs(gaussian_R_tr_1d(mp.mpf("64"), xv)) / lim_mag
        r256 = abs(gaussian_R_tr_1d(mp.mpf("256"), xv)) / lim_mag
        c1_rich = (4 * 256 * (r256 - 1) - 64 * (r64 - 1)) / 3
        rel_err = abs(c1_rich - c1_exact) / abs(c1_exact)
        if rel_err > mp.mpf("1e-3"):
            c1_ok = False
        undershoot_checks.append(
            {
                "x_abs": x_s,
                "z": mp.nstr(zv, 8),
                "C1_exact": mp.nstr(c1_exact, 12),
                "C1_richardson": mp.nstr(c1_rich, 12),
                "rel_err": mp.nstr(rel_err, 6),
                "ratio_at_a256": mp.nstr(r256, 14),
                "approaches_from_below": bool(r256 < 1),
            }
        )
    r16_x1 = abs(gaussian_R_tr_1d(mp.mpf("16.0"), mp.mpf("1.0")))
    lim_x1 = 2 * mp.pi * 4 * mp.exp(-4)
    undershoot_x1_a16 = r16_x1 < lim_x1

    h.check(
        mod,
        "barnes_sharp_time_limit_and_1_over_a_undershoot",
        abs(floor_half - floor_tricomi_half) < mp.mpf("1e-54")
        and barnes_mono_ok
        and c1_ok
        and undershoot_x1_a16,
        {
            "x_crit": mp.nstr(x_crit, 10),
            "C1_x0.5_exact_vs_rich": f"3.375 vs {undershoot_checks[0]['C1_richardson']}",
            "C1_x1.0_exact_vs_rich": f"-0.125 vs {undershoot_checks[1]['C1_richardson']}",
            "x1_a16_abs_R": mp.nstr(r16_x1, 10),
            "x1_sharp_time_limit": mp.nstr(lim_x1, 10),
        },
    )

    # 3.5 General (hA, hB) Tricomi/Whittaker/Laguerre & two-Gamma Mellin-Parseval (50 digits, A7)
    A_2g = mp.mpf("0.75") - mp.mpf("0.4") * 1j
    val_2g = mp.quad(lambda y: mp.gamma(A_2g + 1j * y) * mp.gamma(A_2g - 1j * y) / (2 * mp.pi), [-mp.inf, mp.inf])
    exp_2g = (2 ** (-2 * A_2g)) * mp.gamma(2 * A_2g)
    res_2g = abs(val_2g - exp_2g) / abs(exp_2g)

    gen_h_rows = []
    gen_h_ok = res_2g < mp.mpf("1e-40")
    max_mb_res = mp.mpf(0)
    x_gen = mp.mpf("0.8")
    u_gen = mp.mpf(4) / x_gen
    for hA_s, hB_s in [("0.5", "0.5"), ("1.0", "1.0"), ("0.5", "1.0"), ("1.5", "1.5")]:
        hA_m, hB_m = mp.mpf(hA_s), mp.mpf(hB_s)
        f_tric = barnes_floor_closed(x_gen, hA_m, hB_m)
        f_whit = barnes_floor_whittaker(x_gen, hA_m, hB_m)
        mA, mB = int(2 * hA_m), int(2 * hB_m)
        f_lag = (
            (-2 * mp.pi * 1j * ((-1) ** (mB - 1)) / mp.factorial(mA - 1))
            * (u_gen ** mA) * mp.exp(-u_gen) * mp.laguerre(mB - 1, mA - mB, u_gen)
        )
        c_mb = mp.mpf("2.0")
        h_mb = mp.mpf("0.10")
        N_mb = int(mp.ceil(mp.mpf("100") / h_mb))
        mb_sum = mp.mpc(0)
        for j in range(N_mb + 1):
            t = j * h_mb
            s_mb = c_mb + 1j * t
            w = h_mb * (mp.mpf("0.5") if j == 0 else mp.mpf(1))
            mb_sum += w * mp.gamma(2 * hA_m + s_mb) * mp.gamma(2 * hB_m + s_mb) / mp.gamma(1 + s_mb) * (u_gen ** (-s_mb))
        f_mb = (-2 * mp.pi * 1j / (mp.gamma(2 * hA_m) * mp.gamma(2 * hB_m))) * (2 * mp.re(mb_sum) / (2 * mp.pi))
        res_tw = abs(f_tric - f_whit)
        res_lag = abs(f_tric - f_lag)
        res_mb = abs(f_tric - f_mb)
        max_mb_res = max(max_mb_res, res_mb)
        R_large_a = gaussian_R_tr_1d(mp.mpf("200"), x_gen, hA_m, hB_m)
        rel_large_a = abs(R_large_a - f_tric) / abs(f_tric)
        if not (res_tw < mp.mpf("1e-50") and res_lag < mp.mpf("1e-50") and res_mb < mp.mpf("1e-50") and rel_large_a < mp.mpf("0.05")):
            gen_h_ok = False
        gen_h_rows.append(
            {
                "hA": hA_s,
                "hB": hB_s,
                "Im_Tricomi": mp.nstr(mp.im(f_tric), 24),
                "tricomi_vs_whittaker_res": mp.nstr(res_tw, 6),
                "tricomi_vs_laguerre_res": mp.nstr(res_lag, 6),
                "tricomi_vs_MB_res": mp.nstr(res_mb, 6),
                "rel_dev_a200": mp.nstr(rel_large_a, 8),
            }
        )
    h.check(
        mod,
        "general_hA_hB_tricomi_whittaker_laguerre_50digit",
        gen_h_ok,
        {"two_gamma_rel_res": mp.nstr(res_2g, 6), "max_MB_residual": mp.nstr(max_mb_res, 8), "pairs_verified": 4},
    )

    # 3.6 Narrow-band a -> 0 asymptotic AND |x| > 1 sign check (-ln|x| + c_{hA,hB}) (A9)
    mp.mp.dps = 48
    x_nb = mp.mpf("0.5")
    phi_0 = mp.euler + 4 * mp.log(2)
    c1_exact = 4 * phi_0 * mp.log(x_nb) - 2 * phi_0 ** 2 - 2 * mp.pi ** 2 / 3
    nb_rows = []
    nb_ok = True
    for a_str in ["1e-2", "1e-3", "1e-4", "1e-5"]:
        a_m = mp.mpf(a_str)
        R_ex = gaussian_R_tr_1d(a_m, x_nb)
        R_as = -1j * mp.sqrt(8 * mp.pi * a_m) * mp.exp(-2 * a_m * mp.log(x_nb) ** 2)
        R_as_nlo = R_as * (1 + c1_exact * a_m)
        rel_lo = abs(R_ex - R_as) / abs(R_as)
        rel_nlo = abs(R_ex - R_as_nlo) / abs(R_as)
        if rel_lo > 45 * a_m or rel_nlo > 5000 * (a_m ** 2):
            nb_ok = False
        nb_rows.append(
            {
                "a": a_str,
                "Im_exact": mp.nstr(mp.im(R_ex), 18),
                "Im_asymp_LO": mp.nstr(mp.im(R_as), 18),
                "rel_residual_LO": mp.nstr(rel_lo, 8),
                "rel_residual_NLO": mp.nstr(rel_nlo, 8),
            }
        )
    # Check |x| = 2.0 > 1 (A9): exact exponent uses (-ln|x| + c_{1/2,1/2})
    x_gt1 = mp.mpf("2.0")
    a_gt1 = mp.mpf("1e-4")
    R_gt1 = gaussian_R_tr_1d(a_gt1, x_gt1)
    pred_minus_lnx = mp.sqrt(8 * mp.pi * a_gt1) * mp.exp(-2 * a_gt1 * (-mp.log(x_gt1) + phi_0) ** 2)
    pred_abs_lnx = mp.sqrt(8 * mp.pi * a_gt1) * mp.exp(-2 * a_gt1 * (abs(mp.log(x_gt1)) + phi_0) ** 2)
    err_minus_lnx = abs(abs(R_gt1) - pred_minus_lnx) / abs(R_gt1)
    err_abs_lnx = abs(abs(R_gt1) - pred_abs_lnx) / abs(R_gt1)
    gt1_ok = err_minus_lnx < mp.mpf("1e-3") and err_abs_lnx > err_minus_lnx

    h.check(
        mod,
        "narrow_band_a_to_0_asymptotic_and_x_gt_1_sign",
        nb_ok and mp.mpf(nb_rows[-1]["rel_residual_NLO"]) < mp.mpf("1e-6") and gt1_ok,
        {
            "c1_exact": mp.nstr(c1_exact, 10),
            "rel_residual_NLO_a1e-5": nb_rows[-1]["rel_residual_NLO"],
            "x2_rel_err_minus_lnx": mp.nstr(err_minus_lnx, 6),
            "x2_rel_err_abs_lnx": mp.nstr(err_abs_lnx, 6),
        },
    )

    # 3.7 Fixed-a Lambert-W master action S_eff(x; a) & Table 3 (50 digits, A1)
    eta_s, a_s, x_s, W_s = sp.symbols("eta a x W", positive=True)
    Phi_s = eta_s ** 2 / (8 * a_s) - eta_s * sp.log(1 / x_s) + eta_s * sp.log(eta_s / (4 * sp.E))
    dPhi_sub = sp.expand_log(sp.diff(Phi_s, eta_s).subs(eta_s, 4 * a_s * W_s), force=True).subs(
        sp.log(W_s), -sp.log(a_s) - sp.log(x_s) - W_s
    )
    Phi_sub = sp.expand_log(Phi_s.subs(eta_s, 4 * a_s * W_s), force=True).subs(
        sp.log(W_s), -sp.log(a_s) - sp.log(x_s) - W_s
    )
    lw_sym_ok = (sp.simplify(dPhi_sub) == 0) and (sp.simplify(Phi_sub + (2 * a_s * W_s ** 2 + 4 * a_s * W_s)) == 0)

    mp.mp.dps = 58
    table3_lambertw: List[Dict[str, Any]] = []
    lw_ok = lw_sym_ok
    # Cross-check independent direct u-integral at a=1.0, |x|=0.01 to 45 digits
    R_direct_u_chk = eval_R_Tr_direct_u_50d(mp.mpf("0.01"), mp.mpf("1.0"), dps=48)
    R_trap_chk = gaussian_R_tr_1d(mp.mpf("1.0"), mp.mpf("0.01"))
    direct_u_rel_res = abs(R_direct_u_chk - R_trap_chk) / abs(R_trap_chk)
    if direct_u_rel_res > mp.mpf("1e-44"):
        lw_ok = False

    for a_str in ["1.0", "0.25"]:
        a_fix = mp.mpf(a_str)
        p_fix = trap_J_precomp(a_fix)
        prev_mag = mp.mpf("1e9")
        for x_str in ["0.05", "0.01", "0.001", "1e-4"]:
            xm = mp.mpf(x_str)
            R_v = gaussian_R_tr_1d(a_fix, xm, precomp=p_fix)
            mag = abs(R_v)
            w0 = mp.re(mp.lambertw(1 / (a_fix * xm)))
            eta_star = 4 * a_fix * w0
            S_eff = 2 * a_fix * w0 * w0 + 4 * a_fix * w0
            S_naive = 2 * a_fix * (mp.log(xm) ** 2)
            ratio_naive = mag / mp.exp(-S_naive)
            ratio_seff = mag / mp.exp(-S_eff)
            ratio_bound = mag / ((1 + eta_star) ** mp.mpf("1.5") * mp.exp(-S_eff))
            if not (mag < prev_mag and ratio_bound < mp.mpf("20")):
                lw_ok = False
            prev_mag = mag
            table3_lambertw.append(
                {
                    "a": a_str,
                    "x_abs": x_str,
                    "abs_R_Tr": mp.nstr(mag, 24),
                    "eta_star": mp.nstr(eta_star, 12),
                    "S_eff": mp.nstr(S_eff, 12),
                    "S_naive": mp.nstr(S_naive, 12),
                    "ratio_to_exp_minus_S_naive": mp.nstr(ratio_naive, 10),
                    "ratio_to_exp_minus_S_eff": mp.nstr(ratio_seff, 10),
                    "ratio_to_Thm42_bound": mp.nstr(ratio_bound, 10),
                }
            )
    a1_x1e4_naive_ratio = mp.mpf(table3_lambertw[3]["ratio_to_exp_minus_S_naive"])
    h.check(
        mod,
        "lambertw_master_action_and_table3_50digit",
        lw_ok and a1_x1e4_naive_ratio > mp.mpf("1e16"),
        {
            "direct_u_vs_trap_rel_res": mp.nstr(direct_u_rel_res, 6),
            "a1_x1e4_S_eff": table3_lambertw[3]["S_eff"],
            "a1_x1e4_ratio_to_naive": table3_lambertw[3]["ratio_to_exp_minus_S_naive"],
            "a1_x1e4_ratio_to_Seff": table3_lambertw[3]["ratio_to_exp_minus_S_eff"],
            "a1_x1e4_ratio_to_bound": table3_lambertw[3]["ratio_to_Thm42_bound"],
        },
    )

    # 3.8 Exact resonant clock-bandwidth peak sigma_E^{max}(|x|) across |x| in {0.05, 0.1, 0.25, 0.5, 1.0}
    mp.mp.dps = 48
    peak_rows = []
    peak_ok = True
    for x_str in ["0.05", "0.1", "0.25", "0.5", "1.0"]:
        xm = mp.mpf(x_str)
        with mp.workdps(24):
            phi_g = (mp.sqrt(5) - 1) / 2
            xm_w = mp.mpf(x_str)
            lo_l, hi_l = mp.mpf("-7.5"), mp.mpf("1.0")

            def neg_mag(log_a: mp.mpf) -> mp.mpf:
                return -abs(gaussian_R_tr_1d(mp.exp(log_a), xm_w))

            c_pt = hi_l - phi_g * (hi_l - lo_l)
            d_pt = lo_l + phi_g * (hi_l - lo_l)
            fc, fd = neg_mag(c_pt), neg_mag(d_pt)
            for _ in range(42):
                if fc < fd:
                    hi_l, d_pt, fd = d_pt, c_pt, fc
                    c_pt = hi_l - phi_g * (hi_l - lo_l)
                    fc = neg_mag(c_pt)
                else:
                    lo_l, c_pt, fc = c_pt, d_pt, fd
                    d_pt = lo_l + phi_g * (hi_l - lo_l)
                    fd = neg_mag(d_pt)
            log_a_star_str = mp.nstr((lo_l + hi_l) / 2, 16)

        a_max = mp.exp(mp.mpf(log_a_star_str))
        sig_max = mp.sqrt(a_max)
        peak_val = abs(gaussian_R_tr_1d(a_max, xm))
        v_left = abs(gaussian_R_tr_1d(a_max / 2, xm))
        v_right = abs(gaussian_R_tr_1d(a_max * 2, xm))
        if not (peak_val > v_left and peak_val > v_right):
            peak_ok = False
        sig_asymp = (1 / (2 * abs(mp.log(xm)))) if xm < mp.mpf("0.9") else None
        sig_shifted = 1 / (2 * (-mp.log(xm) + phi_0))
        peak_rows.append(
            {
                "x_abs": x_str,
                "a_max": mp.nstr(a_max, 12),
                "sigma_E_max": mp.nstr(sig_max, 12),
                "sigma_E_asymp_bare": mp.nstr(sig_asymp, 10) if sig_asymp is not None else "n/a",
                "sigma_E_asymp_shifted": mp.nstr(sig_shifted, 10),
                "ratio_to_shifted": mp.nstr(sig_max / sig_shifted, 8),
                "peak_abs_R_Tr": mp.nstr(peak_val, 14),
            }
        )
    h.check(
        mod,
        "resonant_clock_bandwidth_peak_sigma_max",
        peak_ok and mp.mpf(peak_rows[0]["sigma_E_max"]) < mp.mpf(peak_rows[-1]["sigma_E_max"]),
        {
            "sigma_max_x0.05": peak_rows[0]["sigma_E_max"],
            "ratio_shifted_x0.05": peak_rows[0]["ratio_to_shifted"],
            "sigma_max_x0.5": peak_rows[3]["sigma_E_max"],
            "sigma_max_x1.0": peak_rows[-1]["sigma_E_max"],
        },
    )

    results["barnes_convergence"] = barnes_conv_rows
    results["barnes_1_over_a_undershoot"] = {
        "z_crit": mp.nstr(z_crit, 15),
        "x_crit": mp.nstr(x_crit, 15),
        "x1_a16_abs_R": mp.nstr(r16_x1, 16),
        "x1_sharp_time_limit": mp.nstr(lim_x1, 16),
        "checks": undershoot_checks,
    }
    results["general_hA_hB_limits"] = gen_h_rows
    results["narrow_band_asymptotic"] = nb_rows
    results["x_gt_1_narrow_band"] = {
        "x_abs": "2.0",
        "a": "1e-4",
        "abs_R_Tr": mp.nstr(abs(R_gt1), 16),
        "pred_minus_lnx": mp.nstr(pred_minus_lnx, 16),
        "pred_abs_lnx": mp.nstr(pred_abs_lnx, 16),
        "rel_err_minus_lnx": mp.nstr(err_minus_lnx, 6),
        "rel_err_abs_lnx": mp.nstr(err_abs_lnx, 6),
    }
    results["table3_lambertw_action"] = table3_lambertw
    results["resonant_bandwidth_peaks"] = peak_rows
    results["collegial_comparison_note"] = (
        "Direct subtraction of 2607.13665 Eqs. (3.119)-(3.120) yields the factor exp(-pi*(E2+E4)), "
        "compared with exp(-pi*(E2-E4)) printed in Eqs. (3.122)/(3.125). Both forms satisfy Eq. (3.127) "
        "all-orders vanishing; the (3.119)-(3.120) kernel preserves (G1^cr)^* = G2^cr, Re(Delta_Tr) = 0, "
        "thermal E_bar factorization, and the finite sharp-time instanton limit."
    )
    return results


# =============================================================================
# MODULE 4: M4_BandLimited_CLPW_and_HeavyClock
# =============================================================================

def band_limited_G1_zero_2d(
    g_fn: Callable[[mp.mpf], mp.mpf],
    W: mp.mpf,
    E0: mp.mpf,
    n_gl: int = 20,
) -> mp.mpf:
    """Exact 40-digit G1^{cr}(g)|_{x=0} (hA=hB=1/2) on [E0 - W, E0 + W] via 6-triangle splitting."""
    def gtilde(E: mp.mpf) -> mp.mpf:
        return g_fn(E) * mp.exp(-mp.pi * E / 2)

    def Phi(x1: mp.mpf, x2: mp.mpf) -> mp.mpf:
        lo = max(E0 - W, E0 - W - x1, E0 - W - x2, E0 - W - x1 - x2)
        hi = min(E0 + W, E0 + W - x1, E0 + W - x2, E0 + W - x1 - x2)
        if hi <= lo:
            return mp.mpf(0)
        en, ew = gl_interval(n_gl, lo, hi)
        return mp.fsum(
            w * gtilde(e) * gtilde(e + x1) * gtilde(e + x2) * gtilde(e + x1 + x2)
            for e, w in zip(en, ew)
        )

    def integrate_region(
        x1_a: mp.mpf,
        x1_b: mp.mpf,
        x2_lo_fn: Callable[[mp.mpf], mp.mpf],
        x2_hi_fn: Callable[[mp.mpf], mp.mpf],
    ) -> mp.mpf:
        x1n, x1w = gl_interval(n_gl, x1_a, x1_b)
        acc = mp.mpf(0)
        for x1, w1 in zip(x1n, x1w):
            k1 = mp.pi / mp.cosh(mp.pi * x1)
            lo2 = x2_lo_fn(x1)
            hi2 = x2_hi_fn(x1)
            if hi2 <= lo2:
                continue
            x2n, x2w = gl_interval(n_gl, lo2, hi2)
            acc += w1 * k1 * mp.fsum(w2 * (mp.pi / mp.cosh(mp.pi * x2)) * Phi(x1, x2) for x2, w2 in zip(x2n, x2w))
        return acc

    t1 = integrate_region(mp.mpf(0), 2 * W, lambda x1: mp.mpf(0), lambda x1: 2 * W - x1)
    t2 = integrate_region(-2 * W, mp.mpf(0), lambda x1: -2 * W - x1, lambda x1: mp.mpf(0))
    t3 = integrate_region(mp.mpf(0), 2 * W, lambda x1: -x1, lambda x1: mp.mpf(0))
    t4 = integrate_region(mp.mpf(0), 2 * W, lambda x1: -2 * W, lambda x1: -x1)
    return 2 * mp.pi * (t1 + t2 + 2 * (t3 + t4))


def clpw_G1_zero_2d(a: mp.mpf, E0: mp.mpf, n_gl: int = 24) -> mp.mpf:
    """Exact 42-digit G1^{cr}(g_CLPW)|_{x=0} (hA=hB=1/2) for g(E) = theta(E) exp(-(E-E0)^2/(2a))."""
    pref = mp.sqrt(mp.pi * a / 8) * mp.exp(mp.pi ** 2 * a / 2 - 2 * mp.pi * E0)
    s2a = mp.sqrt(2 / a)

    def integrand(x1: mp.mpf, x2: mp.mpf) -> mp.mpf:
        m_lo = max(mp.mpf(0), -x1, -x2, -(x1 + x2))
        arg = s2a * (m_lo - E0 + (x1 + x2) / 2 + mp.pi * a / 2)
        return (
            (mp.pi / mp.cosh(mp.pi * x1))
            * (mp.pi / mp.cosh(mp.pi * x2))
            * mp.exp(-(x1 * x1 + x2 * x2) / (2 * a))
            * mp.erfc(arg)
        )

    xmax = mp.sqrt(2 * a * mp.mpf(115))
    breaks_pos = [mp.mpf(0), min(mp.mpf("1.0"), xmax)]
    if xmax > mp.mpf("1.0"):
        breaks_pos.append(min(mp.mpf("2.5"), xmax))
    if xmax > mp.mpf("2.5"):
        breaks_pos.append(xmax)
    p_nodes, p_weights = composite_gl(n_gl, breaks_pos)
    q1 = mp.fsum(w1 * w2 * integrand(x1, x2) for x1, w1 in zip(p_nodes, p_weights) for x2, w2 in zip(p_nodes, p_weights))
    q3 = mp.fsum(w1 * w2 * integrand(-x1, -x2) for x1, w1 in zip(p_nodes, p_weights) for x2, w2 in zip(p_nodes, p_weights))
    q2 = mp.fsum(w1 * w2 * integrand(-x1, x2) for x1, w1 in zip(p_nodes, p_weights) for x2, w2 in zip(p_nodes, p_weights))
    return 2 * mp.pi * pref * (q1 + q3 + 2 * q2)


def W_hanhu_exact(lam: mp.mpf, gamma: mp.mpf, h_dim: mp.mpf = mp.mpf("0.5"), n_pan_gl: int = 32) -> mp.mpc:
    """Exact 42+ digit Han-Hu spectral density W_gamma(lam) via backward-recurrence H(z, v)."""
    z = h_dim - 1j * lam / 2

    def G(u: mp.mpf) -> mp.mpc:
        return mp.gamma(z + 1j * u) * mp.gamma(z - 1j * u)

    n_use = n_pan_gl if lam <= mp.mpf("10") else 24
    xs, ws, M = gl_right_int_matrix(n_use)
    y_max = mp.mpf(108) / (mp.pi + 2 * gamma)
    tail_breaks = [mp.mpf(0)]
    step = mp.mpf("0.45")
    while tail_breaks[-1] < y_max:
        tail_breaks.append(min(y_max, tail_breaks[-1] + step))
        if tail_breaks[-1] > mp.mpf("2.5"):
            step = min(step * mp.mpf("1.25"), mp.mpf("0.85"))
    yn, yw = composite_gl(n_use, tail_breaks)
    H_right = mp.fsum(w * G(lam / 2 + y) * mp.exp(-2 * gamma * y) for y, w in zip(yn, yw))
    if lam == 0:
        return (2 * H_right) ** 2

    half = lam / 2
    if lam <= mp.mpf("1.0"):
        panels = [-half, half]
    else:
        edges = [mp.mpf(0)]
        step = mp.mpf("0.65")
        while edges[-1] + step < half - mp.mpf("0.15"):
            edges.append(edges[-1] + step)
            step = min(step * mp.mpf("1.4"), mp.mpf("1.4"))
        pts_l = [-half + e for e in edges]
        pts_r = [half - e for e in reversed(edges)]
        panels = (pts_l + pts_r) if (pts_r[0] - pts_l[-1] > mp.mpf("0.05")) else (pts_l[:-1] + [mp.mpf(0)] + pts_r[1:])

    H_curr_right = H_right
    int_H2 = mp.mpc(0)
    for p_idx in range(len(panels) - 2, -1, -1):
        va, vb = panels[p_idx], panels[p_idx + 1]
        mid = (va + vb) / 2
        hp = (vb - va) / 2
        us = [mid + hp * x for x in xs]
        e_shift = [mp.exp(-2 * gamma * (u - va)) for u in us]
        f_vec = [G(u) * es for u, es in zip(us, e_shift)]
        panel_seg = hp * mp.fdot(ws, f_vec)
        H_left_panel = mp.exp(-2 * gamma * (vb - va)) * H_curr_right + panel_seg
        for i in range(n_use):
            seg_i = hp * mp.fdot(M[i], f_vec)
            Hi = mp.exp(-2 * gamma * (vb - us[i])) * H_curr_right + (seg_i / e_shift[i])
            int_H2 += (hp * ws[i]) * (Hi * Hi)
        H_curr_right = H_left_panel
    H_left = H_curr_right
    return mp.exp(-gamma * lam) * ((H_left + H_right) ** 2 + 4 * gamma * int_H2)


def W_hanhu_direct_eq432(k_val: mp.mpf, alpha_val: mp.mpf, h_dim: mp.mpf = mp.mpf("0.5")) -> mp.mpc:
    """Clean-room O(N) spectral evaluation of the folded integral W_alpha(k) (A6 cross-check)."""
    lam = mp.pi * alpha_val / 2
    L_max = mp.mpf("28.0")
    ak = abs(k_val)
    raw_breaks = [mp.mpf(0), mp.mpf("1.5"), mp.mpf("4.0"), mp.mpf("9.0"), mp.mpf("16.0"), L_max]
    if ak > 0 and all(abs(ak - b) > mp.mpf("1e-9") for b in raw_breaks):
        raw_breaks.append(ak)
    raw_breaks = sorted(raw_breaks)

    n_gl = 24
    xs, ws, M = gl_right_int_matrix(n_gl)

    def g_val(v: mp.mpf) -> mp.mpc:
        return mp.gamma(h_dim - 1j * (k_val - v) / 2) * mp.gamma(h_dim - 1j * (k_val + v) / 2)

    # Compute backward cumulative integral tail_I(u) = int_u^{L_max} e^{-lam M} g(M) dM on each panel
    tail_right = mp.mpc(0)
    tot = mp.mpc(0)
    for p_idx in range(len(raw_breaks) - 2, -1, -1):
        va, vb = raw_breaks[p_idx], raw_breaks[p_idx + 1]
        mid = (va + vb) / 2
        hp = (vb - va) / 2
        us = [mid + hp * x for x in xs]
        gs = [g_val(u) for u in us]
        fs = [mp.exp(-lam * u) * g for u, g in zip(us, gs)]
        for i in range(n_gl):
            tail_i = tail_right + hp * mp.fdot(M[i], fs)
            phi_i = 2 * gs[i] * tail_i
            tot += (hp * ws[i]) * (mp.exp(-lam * abs(k_val - us[i])) + mp.exp(-lam * abs(k_val + us[i]))) * phi_i
        tail_right += hp * mp.fdot(ws, fs)
    return tot


def run_m4(h: VerificationHarness) -> Dict[str, Any]:
    mod = "M4_BandLimited_CLPW_and_HeavyClock"
    h.log(f"\n=== {mod} ===")
    mp.mp.dps = 46
    results: Dict[str, Any] = {}

    x_table = [mp.mpf("0.1"), mp.mpf("0.5"), mp.mpf("1.0")]

    # 4.1 Symbolic box 3D slice volume (16/3)W^3 & exact E_bar_min piecewise-linear identity
    W_s, u_s = sp.symbols("W u", positive=True)
    vol3 = 2 * sp.integrate((2 * W_s - u_s) ** 2, (u_s, 0, 2 * W_s))
    vol3_ok = sp.simplify(vol3 - sp.Rational(16, 3) * W_s ** 3) == 0
    box_ratio_ok = sp.simplify((-2 * sp.pi * sp.I * (2 * W_s) ** 4) / (2 * sp.pi * vol3) - (-3 * sp.I * W_s)) == 0
    rng = np.random.default_rng(2026)
    emin_max_err = 0.0
    for _ in range(200):
        kv, k1v, k2v = rng.normal(size=3)
        lhs = max(-(kv + k1v + k2v), kv - k1v + k2v, -kv + k1v + k2v, kv + k1v - k2v)
        rhs = max(abs(k1v), abs(k2v)) + abs(kv - math.copysign(1.0, k1v * k2v) * min(abs(k1v), abs(k2v)))
        emin_max_err = max(emin_max_err, abs(lhs - rhs))
    h.check(
        mod,
        "symbolic_box_slice_volume_and_Ebar_min_identity",
        vol3_ok and box_ratio_ok and emin_max_err < 1e-14,
        {"vol3_exact": str(vol3), "narrow_box_prefactor": "-3*I*W", "Ebar_min_max_err": f"{emin_max_err:.2e}"},
    )

    # 4.2 Compactly supported band-limited filters: cos^2, C_0^inf, and narrow-box sinc^4
    W_val = mp.mpf("0.5")
    E0_shift = mp.mpf("1.25")

    def make_cos_bump(W: mp.mpf, E0: mp.mpf) -> Callable[[mp.mpf], mp.mpf]:
        def fn(E: mp.mpf) -> mp.mpf:
            u = (E - E0) / W
            return mp.mpf(0) if abs(u) >= 1 else mp.cos(mp.pi * u / 2) ** 2
        return fn

    def make_cinf_bump(W: mp.mpf, E0: mp.mpf) -> Callable[[mp.mpf], mp.mpf]:
        def fn(E: mp.mpf) -> mp.mpf:
            u = (E - E0) / W
            return mp.mpf(0) if abs(u) >= 1 else mp.exp(-1 / (1 - u * u))
        return fn

    def eval_band_limited_family(
        label: str,
        g_fn: Callable[[mp.mpf], mp.mpf],
        W: mp.mpf,
        E0: mp.mpf,
        xs_eval: List[mp.mpf],
        n_E: int = 56,
    ) -> Dict[str, Any]:
        if "cinf" in label:
            En, Ew = composite_gl(n_E // 2, [E0 - W, E0, E0 + W])
        else:
            En, Ew = gl_interval(n_E, E0 - W, E0 + W)
        ws_gt = [w * g_fn(E) * mp.exp(-mp.pi * E / 2) for E, w in zip(En, Ew)]
        G1_0 = band_limited_G1_zero_2d(g_fn, W, E0, n_gl=20)
        int_gt = mp.fsum(ws_gt)
        gamma_sup = mp.sqrt(mp.sinh(4 * mp.pi * W) / (4 * mp.pi * W))
        upper_bound = gamma_sup * (2 * mp.pi * (mp.pi ** 2) * (int_gt ** 4)) / G1_0

        sw = [mp.sqrt(w) for w in ws_gt]
        N_e = len(En)
        B_mat = [[sw[j] * sw[k] * mp.gamma(mp.mpf("0.5") - 1j * (En[j] - En[k])) for k in range(N_e)] for j in range(N_e)]
        vals = {}
        for xv in xs_eval:
            dtr = direct_E_hankel_delta_tr(En, ws_gt, xv, h_dim=mp.mpf("0.5"), B_precomp=B_mat)
            rtr = dtr / G1_0
            vals[str(xv)] = {"Im_R_Tr": mp.nstr(mp.im(rtr), 24), "abs_R_Tr": mp.nstr(abs(rtr), 20), "raw": rtr}
        return {"label": label, "W": str(W), "E0": str(E0), "G1_0_unnorm": G1_0, "upper_bound": upper_bound, "vals": vals}

    cos_0 = eval_band_limited_family("cos_bump_W0.5_E0", make_cos_bump(W_val, mp.mpf(0)), W_val, mp.mpf(0), x_table, n_E=52)
    cos_shift = eval_band_limited_family("cos_bump_W0.5_E1.25", make_cos_bump(W_val, E0_shift), W_val, E0_shift, [mp.mpf("0.5")], n_E=52)
    cos_narrow = eval_band_limited_family("cos_bump_W0.2_E0", make_cos_bump(mp.mpf("0.2"), mp.mpf(0)), mp.mpf("0.2"), mp.mpf(0), [mp.mpf("0.5")], n_E=40)
    cinf_0 = eval_band_limited_family("cinf_bump_W0.5_E0", make_cinf_bump(W_val, mp.mpf(0)), W_val, mp.mpf(0), x_table, n_E=56)
    cinf_shift = eval_band_limited_family("cinf_bump_W0.5_E1.25", make_cinf_bump(W_val, E0_shift), W_val, E0_shift, [mp.mpf("0.5")], n_E=56)

    # Narrow-box W=0.01, |x|=0.05 verification of R_Tr^box ~ -3i W sinc^4(W ln|x|)
    with mp.workdps(35):
        W_b = mp.mpf("0.01")
        x_b = mp.mpf("0.05")
        En_b, Ew_b = gl_interval(24, -W_b, W_b)
        ws_b = [w * mp.exp(-mp.pi * E / 2) for E, w in zip(En_b, Ew_b)]
        G1_0_b = band_limited_G1_zero_2d(lambda E: mp.mpf(1) if abs(E) <= W_b else mp.mpf(0), W_b, mp.mpf(0), n_gl=16)
        R_box_num = direct_E_hankel_delta_tr(En_b, ws_b, x_b, h_dim=mp.mpf("0.5")) / G1_0_b
        u_b = W_b * mp.log(x_b)
        R_box_pred = -3j * W_b * ((mp.sin(u_b) / u_b) ** 4)
        box_rel_err = abs(R_box_num - R_box_pred) / abs(R_box_pred)

    cos_shift_res = abs(cos_0["vals"]["0.5"]["raw"] - cos_shift["vals"]["0.5"]["raw"])
    cinf_shift_res = abs(cinf_0["vals"]["0.5"]["raw"] - cinf_shift["vals"]["0.5"]["raw"])
    boltz_res = abs(cos_shift["G1_0_unnorm"] / cos_0["G1_0_unnorm"] - mp.exp(-2 * mp.pi * E0_shift))
    bl_bound_ok = (
        all(abs(cos_0["vals"][str(xv)]["raw"]) <= cos_0["upper_bound"] for xv in x_table)
        and all(abs(cinf_0["vals"][str(xv)]["raw"]) <= cinf_0["upper_bound"] for xv in x_table)
        and abs(cos_narrow["vals"]["0.5"]["raw"]) < abs(cos_0["vals"]["0.5"]["raw"])
        and box_rel_err < mp.mpf("0.01")
    )
    h.check(
        mod,
        "band_limited_cos_Cinf_and_narrow_box_bounds",
        cos_shift_res < mp.mpf("1e-38") and cinf_shift_res < mp.mpf("1e-38") and boltz_res < mp.mpf("1e-40") and bl_bound_ok,
        {
            "cos_E0_shift_residual": mp.nstr(cos_shift_res, 8),
            "cinf_E0_shift_residual": mp.nstr(cinf_shift_res, 8),
            "boltzmann_scaling_res": mp.nstr(boltz_res, 8),
            "cos_W0.5_bound": mp.nstr(cos_0["upper_bound"], 8),
            "narrow_box_sinc4_rel_err": mp.nstr(box_rel_err, 6),
        },
    )

    # 4.3 Positive-energy CLPW clock cutoffs E_i >= 0 (2206.10780 Eqs. (2.9)-(2.10), 2607.13665 Eq. (3.111), A11)
    a_clpw = mp.mpf("0.1")
    R_gauss_a01 = {str(xv): gaussian_R_tr_1d(a_clpw, xv) for xv in x_table}

    def eval_clpw(a_v: mp.mpf, E0_v: mp.mpf, xs_eval: List[mp.mpf]) -> Dict[str, Any]:
        E_max = E0_v + mp.sqrt(2 * a_v * mp.mpf(110))
        breaks = [E_max * k / 3 for k in range(4)]
        En, Ew = composite_gl(18, breaks)
        ws_gt = [w * mp.exp(-(E - E0_v) ** 2 / (2 * a_v) - mp.pi * E / 2) for E, w in zip(En, Ew)]
        G1_0 = clpw_G1_zero_2d(a_v, E0_v, n_gl=24)
        sw = [mp.sqrt(w) for w in ws_gt]
        N_e = len(En)
        B_mat = [[sw[j] * sw[k] * mp.gamma(mp.mpf("0.5") - 1j * (En[j] - En[k])) for k in range(N_e)] for j in range(N_e)]
        vals = {}
        for xv in xs_eval:
            dtr = direct_E_hankel_delta_tr(En, ws_gt, xv, h_dim=mp.mpf("0.5"), B_precomp=B_mat)
            rtr = dtr / G1_0
            vals[str(xv)] = {"Im_R_Tr": mp.nstr(mp.im(rtr), 24), "abs_R_Tr": mp.nstr(abs(rtr), 20), "raw": rtr}
        return {"a": str(a_v), "E0": str(E0_v), "vals": vals}

    clpw_E0 = eval_clpw(a_clpw, mp.mpf("0.0"), x_table)
    clpw_E1 = eval_clpw(a_clpw, mp.mpf("1.0"), x_table)
    clpw_E2 = eval_clpw(a_clpw, mp.mpf("2.0"), [mp.mpf("0.5")])
    dev_E0 = abs(clpw_E0["vals"]["0.5"]["raw"] - R_gauss_a01["0.5"])
    dev_E1 = abs(clpw_E1["vals"]["0.5"]["raw"] - R_gauss_a01["0.5"])
    dev_E2 = abs(clpw_E2["vals"]["0.5"]["raw"] - R_gauss_a01["0.5"])
    tail_scale_E2 = mp.exp(-((mp.mpf("2.0") - mp.pi * a_clpw / 2) ** 2) / (2 * a_clpw))
    h.check(
        mod,
        "clpw_positive_energy_cutoff_and_threshold_recovery",
        dev_E2 < dev_E1 < dev_E0 and dev_E2 < 20 * tail_scale_E2,
        {
            "Gauss_a0.1_x0.5": mp.nstr(abs(R_gauss_a01["0.5"]), 12),
            "CLPW_E0_x0.5": mp.nstr(abs(clpw_E0["vals"]["0.5"]["raw"]), 12),
            "CLPW_E1_x0.5": mp.nstr(abs(clpw_E1["vals"]["0.5"]["raw"]), 12),
            "dev_E2_vs_Gauss": mp.nstr(dev_E2, 6),
            "boundary_tail_scale": mp.nstr(tail_scale_E2, 6),
        },
    )

    # 4.4 Han-Hu W_alpha direct vs backward-recurrence equivalence & D_HH(1) = 16*(ln 2)^2 (A6)
    with mp.workdps(32):
        w_match_rows = []
        w_match_ok = True
        for alpha_s, k_s in [("1.0", "0.7"), ("0.5", "1.3"), ("0.2", "0.4")]:
            al = mp.mpf(alpha_s)
            kv = mp.mpf(k_s)
            gam = mp.pi * al / 2
            ratio_direct = W_hanhu_direct_eq432(kv, al) / W_hanhu_direct_eq432(mp.mpf(0), al)
            ratio_rec = W_hanhu_exact(kv, gam) / W_hanhu_exact(mp.mpf(0), gam)
            rel_diff = abs(ratio_direct - ratio_rec) / abs(ratio_rec)
            if rel_diff > mp.mpf("1e-18"):
                w_match_ok = False
            w_match_rows.append({"alpha": alpha_s, "k": k_s, "rel_diff": mp.nstr(rel_diff, 6)})

        D_HH_1_exact = 16 * (mp.log(2) ** 2)
        D_HH_1_num = 2 * mp.re(W_hanhu_direct_eq432(mp.mpf(0), mp.mpf("1.0")))
        dhh1_err = abs(D_HH_1_exact - D_HH_1_num) / D_HH_1_exact
        D_HH_0_exact = 4 * (mp.pi ** 2)
        D_HH_0_num = 2 * mp.re(W_hanhu_direct_eq432(mp.mpf(0), mp.mpf("0.0")))
        dhh0_err = abs(D_HH_0_exact - D_HH_0_num) / D_HH_0_exact

    h.check(
        mod,
        "hanhu_direct_vs_recurrence_and_D_HH_1_closed_form",
        w_match_ok and dhh1_err < mp.mpf("1e-20") and dhh0_err < mp.mpf("1e-14"),
        {
            "max_W_rel_diff": mp.nstr(max(mp.mpf(r["rel_diff"]) for r in w_match_rows), 6),
            "D_HH_1_exact": mp.nstr(D_HH_1_exact, 14),
            "D_HH_1_rel_err": mp.nstr(dhh1_err, 6),
            "D_HH_0_rel_err": mp.nstr(dhh0_err, 6),
        },
    )

    # 4.5 CLPW |k|^3 singularity coefficient & shifted-log inverse-quartic tail (A6)
    with mp.workdps(26):
        gam_1 = mp.pi / 2
        W0_1 = W_hanhu_exact(mp.mpf(0), gam_1)
        D_HH_1 = 16 * (mp.log(2) ** 2)
        c_half = mp.euler + 4 * mp.log(2)
        ks_fit = [mp.mpf(s) for s in ["1e-4", "2e-4", "4e-4", "8e-4", "1.6e-3"]]
        f_fit = [(W_hanhu_exact(kv, gam_1) / W0_1) / mp.gamma(1 - 1j * kv) for kv in ks_fit]
        kf_np = np.array([float(k) for k in ks_fit])
        rf_np = np.array([float(mp.re(v)) for v in f_fit])
        c_re, *_ = np.linalg.lstsq(np.column_stack([np.ones_like(kf_np), kf_np ** 2, kf_np ** 3, kf_np ** 4]), rf_np, rcond=None)
        a3_num = mp.mpf(float(c_re[2]))
        a3_exact = 2 * (mp.pi ** 3) / (3 * D_HH_1)
        a3_rel_err = abs(a3_num - a3_exact) / a3_exact

        breaks_k = [mp.mpf(0), mp.mpf("0.05"), mp.mpf("0.15"), mp.mpf("0.35"), mp.mpf("0.7"), mp.mpf("1.2")]
        cur = mp.mpf("1.2")
        while cur < mp.mpf("20.0"):
            cur = min(mp.mpf("20.0"), cur + mp.mpf("1.0"))
            breaks_k.append(cur)
        kn_list, kw_list = [], []
        for ka, kb in zip(breaks_k[:-1], breaks_k[1:]):
            xn, xw = gl_interval(12, ka, kb)
            kn_list.extend(xn)
            kw_list.extend(xw)
        Fk_vals = [(W_hanhu_exact(kv, gam_1) / W0_1) / mp.gamma(1 - 1j * kv) for kv in kn_list]
        clpw_tail_rows = []
        for x_s in ["1e-2", "1e-3", "1e-4", "1e-6"]:
            xv = mp.mpf(x_s)
            L = -mp.log(xv)
            val = -2j * mp.re(mp.fsum(w * f * (xv ** (-1j * k)) for k, w, f in zip(kn_list, kw_list, Fk_vals)))
            pred_bare = -1j * (8 * mp.pi ** 3) / (D_HH_1 * (L ** 4))
            pred_shifted = -1j * (8 * mp.pi ** 3) / (D_HH_1 * ((L + c_half) ** 4))
            ratio_bare = mp.im(val) / mp.im(pred_bare)
            ratio_shifted = mp.im(val) / mp.im(pred_shifted)
            clpw_tail_rows.append(
                {
                    "x_abs": x_s,
                    "L": mp.nstr(L, 8),
                    "Im_R_CLPW": mp.nstr(mp.im(val), 14),
                    "Im_asymp_bare": mp.nstr(mp.im(pred_bare), 14),
                    "Im_asymp_shifted": mp.nstr(mp.im(pred_shifted), 14),
                    "ratio_bare": mp.nstr(ratio_bare, 8),
                    "ratio_shifted": mp.nstr(ratio_shifted, 8),
                }
            )
    r_sh_1e6 = mp.mpf(clpw_tail_rows[-1]["ratio_shifted"])
    h.check(
        mod,
        "clpw_k3_singularity_and_shifted_log_inv_quartic_tail",
        a3_rel_err < mp.mpf("1e-3") and mp.mpf("0.85") < r_sh_1e6 < mp.mpf("1.20"),
        {
            "a3_rel_err": mp.nstr(a3_rel_err, 6),
            "x1e6_ratio_bare": clpw_tail_rows[-1]["ratio_bare"],
            "x1e6_ratio_shifted": clpw_tail_rows[-1]["ratio_shifted"],
        },
    )

    # 4.6 Single-slot Han-Hu 15-ray cone LP for all 4 slots in G1^cr and G2^cr & alpha_c = 1/2 (A6)
    alpha_s, E4_s = sp.symbols("alpha E4", positive=True)
    exp_G1_pos = -sp.pi * E4_s + (-sp.pi * E4_s + 2 * sp.pi * (1 - alpha_s) * E4_s)
    exp_G1_neg = -sp.pi * E4_s - sp.pi * E4_s + (-sp.pi * E4_s + 2 * sp.pi * (1 - alpha_s) * E4_s)
    exp_G2_neg = -sp.pi * E4_s - sp.pi * E4_s + (+sp.pi * E4_s + 2 * sp.pi * (1 - alpha_s) * E4_s)
    alpha_c_sym = sp.solve(sp.Eq(exp_G2_neg / E4_s, 0), alpha_s)[0]
    sym_slot_ok = (
        sp.simplify(exp_G1_pos + 2 * sp.pi * alpha_s * E4_s) == 0
        and sp.simplify(exp_G1_neg + sp.pi * (1 + 2 * alpha_s) * E4_s) == 0
        and sp.simplify(exp_G2_neg - sp.pi * (1 - 2 * alpha_s) * E4_s) == 0
        and alpha_c_sym == sp.Rational(1, 2)
    )

    rays = [tuple((mask >> b) & 1 for b in range(4)) for mask in range(1, 16)]

    def ray_exp(which: str, slot: int, u: Tuple[int, ...], x_sign: int) -> sp.Expr:
        u1, u2, u3, u4 = u
        kv = u1 - u2 + u3 - u4
        exp_C = -sp.Rational(1, 2) * (abs(u1 - u2) + abs(u2 - u3) + abs(u3 - u4) + abs(u4 - u1))
        exp_F = -sp.Rational(1, 2) * abs(kv) - sp.Rational(1, 2) * x_sign * kv
        exp_th = -(u2 + u4) if which == "G1" else (-(u1 + u3) + x_sign * kv)
        exp_f = 2 * (1 - alpha_s) * u[slot - 1]
        return sp.simplify(exp_C + exp_F + exp_th + exp_f)

    slot_analysis: Dict[str, Any] = {}
    slot_lp_ok = sym_slot_ok
    for which in ["G1", "G2"]:
        for slot in [1, 2, 3, 4]:
            exps_neg = [ray_exp(which, slot, r, -1) for r in rays]
            exps_pos = [ray_exp(which, slot, r, +1) for r in rays]
            max_049 = max(float(e.subs(alpha_s, sp.Rational(49, 100))) for e in exps_neg)
            max_051 = max(float(e.subs(alpha_s, sp.Rational(51, 100))) for e in exps_neg)
            max_pos_001 = max(float(e.subs(alpha_s, sp.Rational(1, 100))) for e in exps_pos)
            div_below_half = max_049 > 0 and max_051 < 0
            expected_div = (which == "G1" and slot in (1, 3)) or (which == "G2" and slot in (2, 4))
            if (div_below_half != expected_div) or (max_pos_001 >= 0):
                slot_lp_ok = False
            slot_analysis[f"{which}_slot{slot}"] = {
                "x_neg_max_exp_at_alpha_0.49_over_pi": round(max_049, 6),
                "x_neg_max_exp_at_alpha_0.51_over_pi": round(max_051, 6),
                "x_pos_max_exp_at_alpha_0.01_over_pi": round(max_pos_001, 6),
                "diverges_for_alpha_le_half_at_x_neg": div_below_half,
            }
    h.check(
        mod,
        "hanhu_single_slot_15ray_cone_LP_and_alpha_c_half",
        slot_lp_ok,
        {
            "alpha_c": str(alpha_c_sym),
            "G1_conv_slots_x_neg": "2,4",
            "G2_conv_slots_x_neg": "1,3",
            "outer_omega_alpha_both_conv_all_alpha": True,
        },
    )

    # 4.7 Han-Hu (2610.14175 Eqs. (29)-(30), (33)-(35)) symmetric heavy-clock sweep & floor convergence
    floors = {str(xv): barnes_floor_closed(xv) for xv in x_table}

    def eval_hanhu_gamma(gamma_v: mp.mpf, xs_eval: List[mp.mpf]) -> Tuple[Dict[str, mp.mpc], mp.mpf]:
        W0 = W_hanhu_exact(mp.mpf(0), gamma_v)
        lmax = mp.mpf(98) / (mp.pi / 2 + gamma_v)
        l_breaks = [mp.mpf(0)]
        step = mp.mpf("1.8")
        while l_breaks[-1] < lmax:
            l_breaks.append(min(lmax, l_breaks[-1] + step))
            step = min(step * mp.mpf("1.55"), mp.mpf("8.0"))
        tots = {str(xv): mp.mpc(0) for xv in xs_eval}
        l1_bound = mp.mpf(0)
        for la, lb in zip(l_breaks[:-1], l_breaks[1:]):
            ln, lw = gl_interval(16, la, lb)
            for l_val, w_val in zip(ln, lw):
                Wl = W_hanhu_exact(l_val, gamma_v)
                ratio_W = Wl / W0
                inv_g = 1 / mp.gamma(1 - 1j * l_val)
                base = w_val * ratio_W * inv_g
                l1_bound += 2 * w_val * abs(ratio_W) * abs(inv_g)
                for xv in xs_eval:
                    tots[str(xv)] += base * (xv ** (-1j * l_val))
        return {k: -2j * mp.re(v) for k, v in tots.items()}, l1_bound

    w0_hh = W_hanhu_exact(mp.mpf(0), mp.mpf("1.2"))
    w0_1d_exact = (2 * mp.quad(lambda x: (mp.pi / mp.cosh(mp.pi * x)) * mp.exp(-mp.mpf("2.4") * x), [0, mp.inf])) ** 2
    hh_w0_res = abs(w0_hh - w0_1d_exact) / abs(w0_1d_exact)

    hh_rows: List[Dict[str, Any]] = []
    hh_mono_ok = True
    hh_bound_ok = True
    prev_hh = {str(xv): mp.mpf("1e9") for xv in x_table}
    for alpha_str in ["0.8", "0.5", "0.2", "0.05"]:
        alpha_m = mp.mpf(alpha_str)
        gamma_m = mp.pi * alpha_m / 2
        R_map, l1_bnd = eval_hanhu_gamma(gamma_m, x_table)
        row_entry: Dict[str, Any] = {
            "alpha": alpha_str,
            "gamma_eff": mp.nstr(gamma_m, 12),
            "L1_spectral_bound": mp.nstr(l1_bnd, 12),
        }
        for xv in x_table:
            xs = str(xv)
            mag = abs(R_map[xs])
            fl_mag = abs(floors[xs])
            if not (fl_mag < mag < prev_hh[xs]):
                hh_mono_ok = False
            if not (mag <= l1_bnd):
                hh_bound_ok = False
            prev_hh[xs] = mag
            row_entry[f"abs_R_x{xs}"] = mp.nstr(mag, 20)
            row_entry[f"ratio_floor_x{xs}"] = mp.nstr(mag / fl_mag, 10)
        hh_rows.append(row_entry)

    R_unrescaled, bnd_unrescaled = eval_hanhu_gamma(mp.pi / 2 - mp.mpf("0.5"), [mp.mpf("0.5")])
    R_decaying, bnd_decaying = eval_hanhu_gamma(mp.pi / 2 + mp.mpf("0.5"), [mp.mpf("0.5")])
    extra_exp_ok = abs(R_unrescaled["0.5"]) <= bnd_unrescaled and abs(R_decaying["0.5"]) <= bnd_decaying

    h.check(
        mod,
        "hanhu_heavy_clock_monotonicity_bounds_and_floor_convergence",
        hh_w0_res < mp.mpf("1e-40")
        and hh_mono_ok
        and hh_bound_ok
        and extra_exp_ok
        and mp.mpf(hh_rows[-1]["ratio_floor_x1.0"]) < mp.mpf("1.02"),
        {
            "W0_1d_rel_res": mp.nstr(hh_w0_res, 6),
            "alpha_0.05_x1.0_ratio_to_limit": hh_rows[-1]["ratio_floor_x1.0"],
            "alpha_0.05_x0.5_abs_R": hh_rows[-1]["abs_R_x0.5"][:12],
            "alpha_0.05_x0.1_abs_R": hh_rows[-1]["abs_R_x0.1"][:12],
        },
    )

    # 4.8 Assemble Table 2 (Clock-Bandwidth / Non-Traciality Comparison across 13 clock families)
    table2: List[Dict[str, Any]] = []
    for a_str in ["0.05", "0.25", "1.0", "16.0"]:
        a_m = mp.mpf(a_str)
        p_g = trap_J_precomp(a_m)
        row_g = {"clock_family": f"Gaussian (a={a_str}, sigma_E={mp.nstr(mp.sqrt(a_m), 4)})"}
        for xv in x_table:
            row_g[f"abs_R_x{xv}"] = mp.nstr(abs(gaussian_R_tr_1d(a_m, xv, precomp=p_g)), 16)
        table2.append(row_g)

    row_fl = {"clock_family": "Sharp-time a -> inf limit (hA=hB=1/2)"}
    for xv in x_table:
        row_fl[f"abs_R_x{xv}"] = mp.nstr(abs(floors[str(xv)]), 16)
    table2.append(row_fl)

    for fam_name, fam_dict in [
        ("Band-limited cos^2 (W=0.5, E0=0)", cos_0),
        ("Band-limited C_0^inf (W=0.5, E0=0)", cinf_0),
        ("CLPW E>=0 Gaussian (a=0.1, E0=0.0)", clpw_E0),
        ("CLPW E>=0 Gaussian (a=0.1, E0=1.0)", clpw_E1),
    ]:
        r_bl = {"clock_family": fam_name}
        for xv in x_table:
            r_bl[f"abs_R_x{xv}"] = fam_dict["vals"][str(xv)]["abs_R_Tr"]
        table2.append(r_bl)

    for hh_r in hh_rows:
        r_hh = {"clock_family": f"Han-Hu symmetric heavy clock (alpha={hh_r['alpha']})"}
        for xv in x_table:
            r_hh[f"abs_R_x{xv}"] = hh_r[f"abs_R_x{xv}"]
        table2.append(r_hh)

    h.check(
        mod,
        "table2_clock_comparison_completeness",
        len(table2) == 13,
        {"rows": len(table2), "x_columns": "0.1, 0.5, 1.0"},
    )

    results["band_limited_W0.5_cos"] = {k: v["abs_R_Tr"] for k, v in cos_0["vals"].items()}
    results["band_limited_W0.5_cinf"] = {k: v["abs_R_Tr"] for k, v in cinf_0["vals"].items()}
    results["narrow_box_W0.01_x0.05"] = {
        "Im_num": mp.nstr(mp.im(R_box_num), 14),
        "Im_pred": mp.nstr(mp.im(R_box_pred), 14),
        "rel_err": mp.nstr(box_rel_err, 6),
    }
    results["clpw_a0.1_E0"] = {k: v["abs_R_Tr"] for k, v in clpw_E0["vals"].items()}
    results["clpw_a0.1_E1"] = {k: v["abs_R_Tr"] for k, v in clpw_E1["vals"].items()}
    results["hanhu_W_equivalence"] = w_match_rows
    results["D_HH_1_exact_16_ln2_sq"] = mp.nstr(D_HH_1_exact, 20)
    results["clpw_inv_quartic_tail"] = clpw_tail_rows
    results["single_slot_cone_analysis"] = slot_analysis
    results["hanhu_heavy_clock"] = hh_rows
    results["table2_clock_comparison"] = table2
    return results


# =============================================================================
# Main Execution & Bit-for-Bit Deterministic Reporting
# =============================================================================

def main() -> int:
    t0 = time.perf_counter()
    h = VerificationHarness()
    h.log("========================================================================")
    h.log("Reconciled Stage 4 Unified High-Precision Verification Suite")
    h.log("Track: Path (A) -- sds-multipole-antiscrambling-clock-bounds")
    h.log(f"Libraries: sympy={sp.__version__}, mpmath={mp.__version__}, scipy={scipy.__version__}, numpy={np.__version__}")
    h.log("========================================================================")

    m1_res = run_m1(h)
    m2_res = run_m2(h)
    m3_res = run_m3(h)
    m4_res = run_m4(h)

    # Print formatted Table 1, Table 2, and Table 3 to the deterministic log
    h.log("\n--- TABLE 1: 4D SdS_4 19-Point Scrambling Phase Diagram ---")
    h.log(f"{'xi':>10} {'mu(xi)':>12} {'mu_b(xi)':>12} {'nu(xi)':>12} {'Theta*(deg)':>18} {'Theta*(rad)':>18} {'G_mu(-1)':>14}")
    for r in m1_res["table1_phase_diagram_19pt"]:
        h.log(
            f"{float(r['xi']):10.6f} {float(r['mu']):12.8f} {float(r['mu_b']):12.8f} "
            f"{float(r['nu']):12.8f} {mp.nstr(mp.mpf(r['theta_star_deg']), 10):>18} "
            f"{mp.nstr(mp.mpf(r['theta_star_rad']), 10):>18} {float(r['G_mu_antipode']):14.8f}"
        )

    h.log("\n--- TABLE 2: Clock-Bandwidth / Non-Traciality Comparison (|R_Tr|) ---")
    h.log(f"{'Clock Family':<44} {'|x| = 0.1':>18} {'|x| = 0.5':>18} {'|x| = 1.0':>18}")
    for r in m4_res["table2_clock_comparison"]:
        h.log(
            f"{r['clock_family']:<44} {mp.nstr(mp.mpf(r['abs_R_x0.1']), 10):>18} "
            f"{mp.nstr(mp.mpf(r['abs_R_x0.5']), 10):>18} {mp.nstr(mp.mpf(r['abs_R_x1.0']), 10):>18}"
        )

    h.log("\n--- TABLE 3: Fixed-a Lambert-W Saddle Action vs. Naive 2a(ln|x|)^2 (a = 1.0) ---")
    h.log(f"{'|x|':>8} {'|R_Tr|':>24} {'S_eff':>12} {'2(ln|x|)^2':>12} {'|R|/e^{-naive}':>16} {'|R|/e^{-Seff}':>14} {'|R|/Bound':>12}")
    for r in m3_res["table3_lambertw_action"][:4]:
        h.log(
            f"{r['x_abs']:>8} {r['abs_R_Tr']:>24} {r['S_eff'][:10]:>12} {r['S_naive'][:10]:>12} "
            f"{r['ratio_to_exp_minus_S_naive']:>16} {r['ratio_to_exp_minus_S_eff']:>14} {r['ratio_to_Thm42_bound']:>12}"
        )

    summ = h.summary()
    h.log("\n========================================================================")
    h.log(
        f"VERIFICATION SUMMARY: {summ['passed']}/{summ['total']} PASSED, "
        f"{summ['failed']} FAILED, {summ['skipped']} SKIPPED"
    )
    h.log("========================================================================")

    payload = {
        "suite": "Reconciled Stage 4 Unified High-Precision Verification Suite",
        "track": "sds-multipole-antiscrambling-clock-bounds",
        "versions": {
            "sympy": sp.__version__,
            "mpmath": mp.__version__,
            "scipy": scipy.__version__,
            "numpy": np.__version__,
        },
        "summary": summ,
        "assertions": h.records,
        "modules": {
            "M1_Horizon_and_Legendre_Exact": m1_res,
            "M2_Operator_Smearing_and_SO3": m2_res,
            "M3_Exact_Trace_Defect_and_LambertW": m3_res,
            "M4_BandLimited_CLPW_and_HeavyClock": m4_res,
        },
    }

    JSON_PATH.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    LOG_PATH.write_text("\n".join(h.lines) + "\n", encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(f"[timing] verify.py completed in {elapsed:.3f} s", file=sys.stderr, flush=True)
    return 0 if (summ["failed"] == 0 and summ["skipped"] == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
