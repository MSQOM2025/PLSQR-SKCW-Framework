# Preconditioned Matrix-Free Krylov Solver for Inverse Delayed Stochastic Itô–Volterra Systems

Matrix-free Krylov regularization for large-scale inverse delayed stochastic Itô–Volterra integral equations using an $L^2([0,1])$-orthonormal Alpert-type multiwavelet basis, $\mathcal{O}(RN)$ prefix-sum operator evaluation, exact $\mathcal{O}(R^2N)$ left row equilibration, right dyadic Sobolev/Besov scaling $\mathbf{D}_S^{-1} = \operatorname{diag}(2^{-js})$, and an adapted Morozov discrepancy stopping rule (DP).

*(This repository snapshot is anonymized for double-anonymous peer review.)*

## Repository Contents

- **`ml_skcw_core.py`**: Core library implementing:
  - Exact $\mathcal{O}(pN)$ two-scale $L^2$-orthonormal multiwavelet transforms (`fwt_synthesis`, `fwt_analysis`),
  - Local interior Gauss–Chebyshev (type-I) collocation and $\mathcal{O}(RN)$ forward/adjoint Volterra and Itô operators (`RetardedSIVIEOperator`),
  - Chebyshev separable expansion for smooth non-separable kernels (`chebyshev_separable_kernel`),
  - Exact $\mathcal{O}(R^2N)$ matrix-free row-norm equilibration $\mathbf{D}_L^{-1}$ and right dyadic scaling $\mathbf{D}_S^{-1}$ (`build_two_sided_hdp`, `make_two_sided_operator`, `make_right_only_operator`),
  - $\mathcal{O}(N)$ banded-Cholesky tridiagonal $H^1$ ($s=1$) baseline preconditioner (`build_h1_preconditioner`),
  - Paige–Saunders LSQR with the discrepancy stopping rule (`solve_plsqr_dsc`) and Hybrid Golub–Kahan with DP/GCV (`solve_hybrid_gk`),
  - Machine-precision self-verification tests (`run_self_tests`).

- **`run_upgraded_benchmarks.py`**: Full oracle-free, non-inverse-crime benchmark suite generating reference observations on fine meshes ($k_{\mathrm{ref}} \ge \max\{k+2, 14\}$, up to $N_{\mathrm{ref}} = 1{,}048{,}576$):
  - **Example 1**: Ensemble pathwise consistency ($N_{\mathrm{MC}} = 100$, $N = 1{,}024$),
  - **Example 2**: Three-way spectral conditioning ($k = 4 \dots 8$, $\mathrm{amp}_2 = 0.25$),
  - **Example 3**: Semi-convergence trajectory and DP stopping ($N = 1{,}024$),
  - **Example 4**: Large-scale scalability up to $N = 262{,}144$ ($2.229\text{ s}$, $100.80\text{ MB}$), comparing two-sided, right-only, and unpreconditioned LSQR,
  - **Example 5**: Multi-frequency spectral retention at $N = 131{,}072$ ($96.85\%$ high-frequency retention),
  - **Example 6**: Verification of the $s > 1/2$ spectral phase transition under strong Itô forcing ($\mathrm{amp}_2 = 0.25$) on a jump-and-spike target (comparing none, left-only, two-sided $s=0.20$, tridiagonal $H^1$, two-sided $s=0.55$, and right-only $s=0.55$),
  - **Example 7**: Non-separable smooth Gaussian kernel ($R_0 = 16$, $R_{\mathrm{tot}} = 18$) up to $N = 131{,}072$,
  - **Tripartite Error, Baselines, & Sensitivity**: Projection-based error decomposition, baseline comparisons (unpreconditioned, left-only, right-only, two-sided, tridiagonal $H^1$, Tikhonov–LSQR, and Hybrid GK with DP/GCV), and 5-seed hyperparameter sensitivity across both weak-Itô and strong-Itô ($s \in [0.45, 0.70]$) regimes.

- **`run_applied_and_spectral_addons.py`**: Generates:
  - `Fig_Spectral_Phase_Transition.pdf` (empirical verification of the $s = 1/2$ spectral phase transition across $N = 32\text{--}2{,}048$),
  - `Example8_Viscoelastic.pdf` (oracle-free delayed viscoelastic Prony relaxation case study at $N = 32{,}768$, including right-only $s = 0.55$).

## Requirements

- Python $\ge 3.10$ (tested on Python 3.13)
- `numpy`, `scipy`, `matplotlib`

```bash
pip install numpy scipy matplotlib

## Requirements

- Python $\ge 3.10$ (tested on Python 3.13)
- `numpy`, `scipy`, `matplotlib`

```bash
pip install numpy scipy matplotlib
