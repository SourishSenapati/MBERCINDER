"""
GPU-Accelerated MBAR Solver (CuPy CUDA) with float64 Newton polish and
autocorrelation-aware uncertainties, plus a CPU/PyMBAR verification wrapper.

Free energies and the overlap matrix are computed in float64. The fixed-point
iteration runs on the GPU when CuPy is available, then a damped Newton
refinement on the exact MBAR dual Hessian drives the gradient to ~1e-12.

Uncertainties: with account_for_autocorrelation=False the asymptotic
covariance is the standard MBAR result (matches pymbar for i.i.d. samples).
With account_for_autocorrelation=True each state's covariance row/column is
scaled by sqrt(g_k), g_k being the Chodera (2007) statistical inefficiency of
that state's own reduced-potential series. This is a conservative
approximation, not an exact correlated-sample MBAR covariance.

Licenses: CuPy (MIT), NumPy (BSD), PyMBAR (MIT).
"""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np

if os.environ.get("ALCHEM_NO_CUPY") == "1":
    cp = None
    HAS_CUPY = False
else:
    try:
        import cupy as cp  # type: ignore

        HAS_CUPY = bool(cp.cuda.is_available())
    except Exception:
        cp = None
        HAS_CUPY = False


def _series_inefficiency(x: np.ndarray) -> float:
    """Chodera (2007) initial-positive-sequence statistical inefficiency g >= 1."""
    n = int(len(x))
    if n < 8:
        return 1.0
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    var = float(np.dot(x, x)) / n
    if var <= 1e-300:
        return 1.0
    nfft = 1 << (2 * n - 1).bit_length()
    fx = np.fft.rfft(x, nfft)
    acov = np.fft.irfft(fx * np.conj(fx), nfft)[:n]
    g = 1.0
    for t in range(1, n - 1):
        c_t = float(acov[t]) / (n - t) / var
        if c_t <= 0.0:
            break
        g += 2.0 * c_t * (1.0 - t / n)
    return float(min(max(1.0, g), max(1.0, n / 4.0)))


def compute_state_statistical_inefficiency(u_kn: np.ndarray, N_k: np.ndarray) -> np.ndarray:
    """Per-state g_k from the reduced potential of each state's own samples."""
    u = np.asarray(u_kn, dtype=np.float64)
    nk = np.asarray(N_k, dtype=np.int64)
    g = np.ones(len(nk), dtype=np.float64)
    off = 0
    for k in range(len(nk)):
        n = int(nk[k])
        if n >= 8:
            g[k] = _series_inefficiency(u[k, off : off + n])
        off += n
    return g


def _probs(u: np.ndarray, N: np.ndarray, f: np.ndarray) -> np.ndarray:
    """P[n, k] = N_k exp(f_k - u_kn) / sum_j N_j exp(f_j - u_jn), float64."""
    log_N = np.log(np.maximum(N, 1.0))
    terms = (log_N + f)[:, None] - u
    m = terms.max(axis=0, keepdims=True)
    log_den = m + np.log(np.exp(terms - m).sum(axis=0, keepdims=True))
    return np.exp(terms - log_den).T


def _newton_polish(u: np.ndarray, N: np.ndarray, f: np.ndarray, iters: int = 12) -> np.ndarray:
    f = f - f[0]
    for _ in range(iters):
        P = _probs(u, N, f)
        grad = P.sum(axis=0) - N
        gmax = float(np.max(np.abs(grad)))
        if gmax < 1e-10:
            break
        H = np.diag(P.sum(axis=0)) - P.T @ P
        step = -np.linalg.pinv(H, rcond=1e-12) @ grad
        mx = float(np.max(np.abs(step)))
        if mx > 1.0:
            step *= 1.0 / mx
        f_new = f + step
        f_new -= f_new[0]
        if float(np.max(np.abs(_probs(u, N, f_new).sum(axis=0) - N))) <= gmax:
            f = f_new
        else:
            f = f + 0.5 * step
            f -= f[0]
    return f


def solve_mbar_gpu(
    u_kn: np.ndarray,
    N_k: np.ndarray,
    tol: float = 1e-12,
    max_iter: int = 1000,
    use_gpu: bool = True,
    account_for_autocorrelation: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve MBAR in float64. Returns (Delta_f, dDelta_f, overlap), all (K, K),
    free energies and SEs in k_B T units.
    """
    u_np = np.asarray(u_kn, dtype=np.float64)
    N_np = np.asarray(N_k, dtype=np.float64)
    K, N = u_np.shape
    assert N_np.shape == (K,) and int(np.sum(N_np)) == N

    xp = cp if (use_gpu and HAS_CUPY) else np
    u = xp.asarray(u_np)
    N_vec = xp.asarray(N_np)
    log_N = xp.log(xp.maximum(N_vec, 1.0))

    # BAR-style sequential initialisation
    f = xp.zeros(K, dtype=xp.float64)
    offset = 0
    for k in range(K - 1):
        nk = int(N_np[k])
        nkp1 = int(N_np[k + 1])
        du_f = u[k + 1, offset : offset + nk] - u[k, offset : offset + nk]
        du_r = u[k, offset + nk : offset + nk + nkp1] - u[k + 1, offset + nk : offset + nk + nkp1]
        df_step = 0.5 * (xp.mean(du_f) - xp.mean(du_r)) if (nk > 0 and nkp1 > 0) else 0.0
        f[k + 1] = f[k] + df_step
        offset += nk
    f -= f[0]

    # Fixed-point iteration (log-sum-exp stabilised); stop early, Newton finishes
    for _ in range(max_iter):
        terms = (log_N + f)[:, None] - u
        m_n = xp.max(terms, axis=0, keepdims=True)
        log_denom = m_n + xp.log(xp.sum(xp.exp(terms - m_n), axis=0, keepdims=True))
        log_w_unnorm = -u - log_denom
        m_k = xp.max(log_w_unnorm, axis=1, keepdims=True)
        f_new = -(m_k[:, 0] + xp.log(xp.sum(xp.exp(log_w_unnorm - m_k), axis=1)))
        f_new -= f_new[0]
        done = float(xp.max(xp.abs(f_new - f))) < max(tol, 1e-3 if max_iter > 60 else tol)
        f = f_new
        if done:
            break

    f_cpu = cp.asnumpy(f) if (use_gpu and HAS_CUPY) else np.asarray(f)
    f_cpu = _newton_polish(u_np, N_np, f_cpu)

    P = _probs(u_np, N_np, f_cpu)  # (N, K), rows sum to 1
    W = P / np.maximum(N_np[None, :], 1.0)  # normalised weights, columns sum to 1
    overlap = (N_np[:, None] * W.T) @ W
    overlap = 0.5 * (overlap + overlap.T)

    H = np.diag(N_np) - P.T @ P
    cov_full = np.linalg.pinv(H, rcond=1e-12) - np.diag(np.where(N_np > 0, 1.0 / N_np, 0.0))
    cov_full = 0.5 * (cov_full + cov_full.T)
    if account_for_autocorrelation:
        sg = np.sqrt(compute_state_statistical_inefficiency(u_np, N_np))
        cov_full = cov_full * sg[:, None] * sg[None, :]

    Delta_f = f_cpu[None, :] - f_cpu[:, None]
    diag_cov = np.diag(cov_full)
    var_mat = np.maximum(0.0, diag_cov[:, None] + diag_cov[None, :] - 2.0 * cov_full)
    return Delta_f, np.sqrt(var_mat), overlap


if __name__ == "__main__":
    import pymbar

    rng = np.random.default_rng(2027)
    K, n_per = 15, 60
    N_k = np.full(K, n_per, dtype=np.int64)
    xs = np.concatenate([rng.normal(loc=0.4 * k, scale=1.0, size=n_per) for k in range(K)])
    u_kn = np.vstack([0.5 * (xs - 0.4 * k) ** 2 for k in range(K)])
    mb = pymbar.MBAR(u_kn, N_k, initialize="BAR")
    ref = mb.compute_free_energy_differences()
    ov_ref = mb.compute_overlap()["matrix"]

    df_c, ddf_c, ov_c = solve_mbar_gpu(u_kn, N_k, use_gpu=False, account_for_autocorrelation=False)
    print(
        f"i.i.d. CPU: max|dF - pymbar|={np.max(np.abs(df_c - ref['Delta_f'])):.2e} | "
        f"max|SE - pymbar|={np.max(np.abs(ddf_c - ref['dDelta_f'])):.2e} | "
        f"max|Ov - pymbar|={np.max(np.abs(ov_c - ov_ref)):.2e}"
    )
    g_iid = compute_state_statistical_inefficiency(u_kn, N_k)
    print(f"i.i.d. mean g = {g_iid.mean():.3f} (expect ~1)")

    # AR(1) correlated series (rho = 0.8): g should be ~ (1+rho)/(1-rho) = 9
    rho, n_ar = 0.8, 400
    N_ar = np.full(K, n_ar, dtype=np.int64)
    cols = []
    for k in range(K):
        e = rng.normal(size=n_ar)
        x = np.empty(n_ar)
        x[0] = e[0]
        for t in range(1, n_ar):
            x[t] = rho * x[t - 1] + np.sqrt(1 - rho ** 2) * e[t]
        cols.append(x + 0.4 * k)
    xa = np.concatenate(cols)
    u_ar = np.vstack([0.5 * (xa - 0.4 * k) ** 2 for k in range(K)])
    g_ar = compute_state_statistical_inefficiency(u_ar, N_ar)
    _, ddf_plain, _ = solve_mbar_gpu(u_ar, N_ar, use_gpu=False, account_for_autocorrelation=False)
    _, ddf_corr, _ = solve_mbar_gpu(u_ar, N_ar, use_gpu=False, account_for_autocorrelation=True)
    print(
        f"AR(1) rho=0.8: mean g={g_ar.mean():.2f} | SE(0->K-1) plain={ddf_plain[0, -1]:.4f} "
        f"corrected={ddf_corr[0, -1]:.4f} ratio={ddf_corr[0, -1] / ddf_plain[0, -1]:.2f}"
    )
    print(f"HAS_CUPY={HAS_CUPY}")
