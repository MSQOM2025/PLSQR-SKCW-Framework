"""
run_applied_and_spectral_addons.py
Generates:
  1. Fig_Spectral_Phase_Transition.pdf (early visual proof of Theorem 4 / Corollary 1 at N=1024)
  2. Example8_Viscoelastic.pdf + console table (Delayed Viscoelastic Prony Relaxation Recovery at N=32,768)
Uses the existing ml_skcw_core.py and non-inverse-crime reference generator.
"""

from __future__ import annotations
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from ml_skcw_core import (
    build_local_basis,
    RetardedSIVIEOperator,
    SeparableKernel,
    build_two_sided_hdp,
    make_two_sided_operator,
    build_h1_preconditioner,
    make_h1_operator,
    solve_plsqr_dsc,
)
from run_upgraded_benchmarks import (
    _eval_ref_cumulative_term,
    build_reference_problem,
    TAU_SAFE,
    EPS_S,
)

OUT_DIR = Path(__file__).resolve().parent


def generate_spectral_phase_figure():
    print("\n--- Generating Early Spectral Intuition Figure (N=1024, amp2=0.25) ---")
    k, p, tau = 9, 4, 0.1
    basis = build_local_basis(p)
    rng = np.random.default_rng(7)
    z_fn = lambda t: np.zeros_like(t)
    op, *_ = build_reference_problem(
        k, p, tau, lambda t: np.sin(2.0 * np.pi * t), z_fn, z_fn, rng,
        amp2=0.25, basis=basis, k_ref=12
    )
    op_det = RetardedSIVIEOperator(
        k, p, tau=tau, K0=op.K0, K1=op.K1, K2=op.K2,
        dW=np.zeros_like(op.dW), T_end=1.0, basis=basis
    )
    A_w = op.assemble_explicit_for_diagnostics()
    A_w_det = op_det.assemble_explicit_for_diagnostics()

    hdp0 = build_two_sided_hdp(op, s=0.0)
    sv_det0 = np.linalg.svd(hdp0.w_left[:, None] * A_w_det, compute_uv=False)
    sv_tot0 = np.linalg.svd(hdp0.w_left[:, None] * A_w, compute_uv=False)

    hdp55 = build_two_sided_hdp(op, s=0.55)
    sv_det55 = np.linalg.svd((hdp55.w_left[:, None] * A_w_det) * hdp55.d_s_inv[None, :], compute_uv=False)
    sv_tot55 = np.linalg.svd((hdp55.w_left[:, None] * A_w) * hdp55.d_s_inv[None, :], compute_uv=False)

    idx = np.arange(1, op.N + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))
    ax1.semilogy(idx, sv_det0, "k-", lw=1.7, label=r"Deterministic core $\sigma_i(\widetilde{\mathbf{A}}_{\mathrm{det}})$")
    ax1.semilogy(idx, sv_tot0, "r--", lw=1.4, label=r"Full Itô operator $\sigma_i(\widetilde{\mathbf{A}})$")
    ax1.set_title(r"(a) Unstabilized Spectrum ($s = 0.00 \leq 1/2$)")
    ax1.set_xlabel("Singular Value Index $i$")
    ax1.set_ylabel("Singular Value")
    ax1.legend(fontsize=8.5)
    ax1.grid(True, which="both", alpha=0.25)

    ax2.semilogy(idx, sv_det55, "k-", lw=1.7, label=r"Deterministic core $\sigma_i(\widetilde{\mathbf{A}}_{\mathrm{det}})$")
    ax2.semilogy(idx, sv_tot55, "b--", lw=1.5, label=r"Full Itô operator $\sigma_i(\widetilde{\mathbf{A}})$")
    ax2.set_title(r"(b) Stabilized Spectrum ($s = 0.55 > 1/2$)")
    ax2.set_xlabel("Singular Value Index $i$")
    ax2.set_ylabel("Singular Value")
    ax2.legend(fontsize=8.5)
    ax2.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "Fig_Spectral_Phase_Transition.pdf", bbox_inches="tight")
    plt.close(fig)

    half = op.N // 2
    print(f"Trailing max perturbation (i >= N/2) at s=0.00: {np.max(np.abs(sv_tot0[half:] - sv_det0[half:])):.4e}")
    print(f"Trailing max perturbation (i >= N/2) at s=0.55: {np.max(np.abs(sv_tot55[half:] - sv_det55[half:])):.4e}")


def viscoelastic_loading(t: np.ndarray) -> np.ndarray:
    """Physical strain-rate protocol: cyclic loading + step hold + localized impact pulse."""
    return (
        0.6 * np.sin(2.0 * np.pi * t)
        + 0.5 * ((t >= 0.15) & (t <= 0.55)).astype(float)
        + 2.0 * np.exp(-0.5 * ((t - 0.75) / 0.012) ** 2)
    )


def run_viscoelastic_case_study():
    print("\n--- Running Applied Case Study: Delayed Viscoelastic Relaxation (N=32,768) ---")
    k, k_ref, p, tau = 14, 18, 4, 0.1
    T_end = 1.0
    basis = build_local_basis(p)
    rng = np.random.default_rng(2026)

    M_int = 1 << (k - 1)
    M_ref = 1 << (k_ref - 1)
    m_sub = 1 << (k_ref - k)
    h = T_end / M_int
    h_ref = T_end / M_ref

    dW_ref = rng.normal(0.0, np.sqrt(h_ref), size=M_ref)
    dW_solver = dW_ref.reshape(M_int, m_sub).sum(axis=1)

    t_grid = RetardedSIVIEOperator.collocation_grid(k, p, T_end=T_end, basis=basis)
    t_ref = RetardedSIVIEOperator.collocation_grid(k_ref, p, T_end=T_end, basis=basis)

    loc_idx = np.clip(np.floor(0.5 * (basis.x_nodes + 1.0) * m_sub).astype(int), 0, m_sub - 1)
    v_idx = (np.arange(M_int)[:, None] * m_sub) + loc_idx[None, :]
    theta = (t_grid - v_idx * h_ref) / h_ref
    z_bb = rng.standard_normal((M_int, p))
    dW_local = theta * dW_ref[v_idx] + np.sqrt(np.maximum(theta * (1.0 - theta), 0.0) * h_ref) * z_bb

    x_ref = viscoelastic_loading(t_ref)
    t_del = t_ref - tau
    x_del_ref = np.where(t_del < 0.0, 0.0, viscoelastic_loading(t_del))

    # 3-term Prony-series viscoelastic relaxation modulus: 1.0 + 2.5*exp(-2.5*(t-s)) + 1.5*exp(-8.0*(t-s))
    a00, b00, b00_ref = np.ones_like(t_grid), np.ones_like(t_grid), np.ones_like(t_ref)
    a01, b01, b01_ref = 2.5 * np.exp(-2.5 * (t_grid - 0.5)), np.exp(2.5 * (t_grid - 0.5)), np.exp(2.5 * (t_ref - 0.5))
    a02, b02, b02_ref = 1.5 * np.exp(-8.0 * (t_grid - 0.5)), np.exp(8.0 * (t_grid - 0.5)), np.exp(8.0 * (t_ref - 0.5))
    K0 = SeparableKernel([a00, a01, a02], [b00, b01, b02])

    g_k0 = (
        _eval_ref_cumulative_term(a00, b00_ref, x_ref, basis.w_ref, h_ref, v_idx, theta)
        + _eval_ref_cumulative_term(a01, b01_ref, x_ref, basis.w_ref, h_ref, v_idx, theta)
        + _eval_ref_cumulative_term(a02, b02_ref, x_ref, basis.w_ref, h_ref, v_idx, theta)
    )

    # Delayed feedback K1 (tau = 0.10) & thermal/microstructural stochastic perturbation K2 (amp2 = 0.20)
    a1, b1, b1_ref = 0.8 * np.exp(-2.0 * (t_grid - 0.5)), np.exp(2.0 * (t_grid - 0.5)), np.exp(2.0 * (t_ref - 0.5))
    K1 = SeparableKernel([a1], [b1])
    g_k1 = _eval_ref_cumulative_term(a1, b1_ref, x_del_ref, basis.w_ref, h_ref, v_idx, theta)

    amp2 = 0.20
    a2, b2, b2_ref = amp2 * np.ones_like(t_grid), np.ones_like(t_grid), np.ones_like(t_ref)
    K2 = SeparableKernel([a2], [b2])
    g_k2 = _eval_ref_cumulative_term(
        a2, b2_ref, x_del_ref, basis.w_ref, h_ref, v_idx, theta,
        stochastic=True, dW_ref=dW_ref, dW_local=dW_local
    )

    op = RetardedSIVIEOperator(k, p, tau=tau, K0=K0, K1=K1, K2=K2, dW=dW_solver, T_end=T_end, basis=basis)
    b_w_exact = (g_k0 + g_k1 + g_k2).ravel() / np.sqrt(op.N)
    noise_std = 2e-4 * float(np.linalg.norm(b_w_exact))
    b_w_noisy = b_w_exact + (noise_std / np.sqrt(op.N)) * rng.standard_normal(op.N)

    x_true = viscoelastic_loading(t_grid).ravel()
    norm_x = float(np.linalg.norm(x_true))
    delta_tau = amp2 * np.sqrt(abs(tau - op.d_shift * op.h)) * float(np.sqrt(np.mean(x_true ** 2)))
    delta_prior = float(np.hypot(noise_std, delta_tau))

    def eval_err(c_sol):
        xr = op.eval_basis_at_nodes(c_sol).ravel()
        return xr, float(np.linalg.norm(xr - x_true)) / norm_x

    t0 = time.perf_counter()
    r_raw = solve_plsqr_dsc(op, b_w_noisy, np.ones(op.N), delta_prior, tau_safe=TAU_SAFE, eps_s=EPS_S, m_max=200)
    t_raw = time.perf_counter() - t0
    _, e_raw = eval_err(r_raw.c_sol)

    h_left = build_two_sided_hdp(op, s=0.0)
    A_left = make_two_sided_operator(op, h_left)
    t0 = time.perf_counter()
    r_left = solve_plsqr_dsc(A_left, h_left.w_left * b_w_noisy, h_left.d_s_inv, delta_prior, tau_safe=TAU_SAFE, eps_s=EPS_S, m_max=200)
    t_left = time.perf_counter() - t0
    _, e_left = eval_err(r_left.c_sol)

    h_20 = build_two_sided_hdp(op, s=0.20)
    A_20 = make_two_sided_operator(op, h_20)
    t0 = time.perf_counter()
    r_20 = solve_plsqr_dsc(A_20, h_20.w_left * b_w_noisy, h_20.d_s_inv, delta_prior, tau_safe=TAU_SAFE, eps_s=EPS_S, m_max=200)
    t_20 = time.perf_counter() - t0
    x_20, e_20 = eval_err(r_20.c_sol)

    h1_prec = build_h1_preconditioner(op, t_grid, h_left.w_left, alpha=0.10)
    A_h1 = make_h1_operator(h1_prec)
    t0 = time.perf_counter()
    r_h1 = solve_plsqr_dsc(A_h1, h_left.w_left * b_w_noisy, np.ones(op.N), delta_prior, tau_safe=TAU_SAFE, eps_s=EPS_S, m_max=200, y_to_c_fn=h1_prec.y_to_c)
    t_h1 = time.perf_counter() - t0
    x_h1, e_h1 = eval_err(r_h1.c_sol)

    t0 = time.perf_counter()
    h_55 = build_two_sided_hdp(op, s=0.55)
    A_55 = make_two_sided_operator(op, h_55)
    r_55 = solve_plsqr_dsc(A_55, h_55.w_left * b_w_noisy, h_55.d_s_inv, delta_prior, tau_safe=TAU_SAFE, eps_s=EPS_S, m_max=200)
    t_55 = time.perf_counter() - t0
    x_55, e_55 = eval_err(r_55.c_sol)

    print(f"Raw+DSC (s=0):          m*={r_raw.m_stop:3d} | RelErr={e_raw:.4e} | {t_raw:.4f}s")
    print(f"Left-Only HDP (s=0):    m*={r_left.m_stop:3d} | RelErr={e_left:.4e} | {t_left:.4f}s")
    print(f"Two-Sided HDP (s=0.20): m*={r_20.m_stop:3d} | RelErr={e_20:.4e} | {t_20:.4f}s")
    print(f"Tridiagonal H^1 (s=1):  m*={r_h1.m_stop:3d} | RelErr={e_h1:.4e} | {t_h1:.4f}s")
    print(f"PLSQR-ML-SKCW (s=0.55): m*={r_55.m_stop:3d} | RelErr={e_55:.4e} | {t_55:.4f}s")

    t_vec = t_grid.ravel()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.2))
    ax1.plot(t_vec, x_true, "k-", lw=1.6, label="Exact Strain-Rate Loading")
    ax1.plot(t_vec, x_20, "r-", alpha=0.45, lw=0.7, label=r"$s = 0.20$ ($s < 1/2$)")
    ax1.plot(t_vec, x_55, "b--", lw=1.4, label=r"PLSQR ($s = 0.55 > 1/2$)")
    ax1.set_title(r"(a) Viscoelastic Loading Recovery ($N = 32,768$)")
    ax1.set_xlabel(r"$t$")
    ax1.set_ylabel(r"Strain Rate $X(t)$")
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.25)

    zoom = (t_vec >= 0.50) & (t_vec <= 0.80)
    ax2.plot(t_vec[zoom], x_true[zoom], "k-", lw=1.7, label="Exact Step + Impact")
    ax2.plot(t_vec[zoom], x_h1[zoom], "g-.", lw=1.3, label=r"Tridiagonal $H^1$ ($s = 1$)")
    ax2.plot(t_vec[zoom], x_55[zoom], "b--", lw=1.5, label=r"PLSQR ($s = 0.55$)")
    ax2.set_title(r"(b) Hold-Release & Impact Pulse ($t \in [0.50, 0.80]$)")
    ax2.set_xlabel(r"$t$")
    ax2.set_ylabel(r"Strain Rate $X(t)$")
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "Example8_Viscoelastic.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    generate_spectral_phase_figure()
    run_viscoelastic_case_study()