"""Hardware Boost & Fast-E5 Readiness Benchmark (Hunter Sprint 1).

1. Non-destructive GPU audit via `nvidia-smi` (GTX 1660 Ti Mobile, driver, VRAM, max CUDA)
   and package check (`numba`, `llvmlite`, `numpy`, `scipy`, `statsmodels`, `polars`,
   `torch`, `cupy`), emitting the exact recommended Stage 2 PyTorch CUDA wheel command
   without installing `torch` yet.
2. Standalone Numba `@njit(cache=True)` prototype of `solver_v3.py`'s hot inner SA loop
   (`_run_sa_homophonic`: incremental C_out_let / C_in_let + symmetric-KL regularizer +
   1-symbol / 2-symbol / 2-letter cluster moves + greedy coordinate-ascent polish),
   benchmarked directly against the locked pure-NumPy `solver_v3._run_sa_homophonic` on
   `seed = 42`, `S3_naibbe_2025_official` at BOTH `N = 1,200` and `N = 6,000`:
     - Verifies exact objective parity (`max|diff| < 1e-9`) and exact mapping parity!
     - Reports JIT compile time, warm 12-restart x 16,000-step wall-clock speedup, and steps/sec.
3. Bonus `@njit(cache=True)` prototype of `solver_v3.greedy_4gram_polish` verifying exact
   parity (`max|diff_bpc| < 1e-9`) and reporting full Stage 2 end-to-end speedup potential.
"""

from __future__ import annotations

import importlib.metadata as importlib_meta
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter
from typing import Any, Sequence

import numpy as np
from numba import njit

from experiments.e1_calibration.control_texts import load_control_corpus
from experiments.e4_cryptanalysis.controls_e4 import (
    generate_s3_labeled,
    load_all_disjoint_lms,
    split_train_test_lines,
)
from experiments.e4_cryptanalysis.solver_v3 import (
    K23,
    SYM_EOS,
    SYM_PAD,
    _freq_tier_init,
    _pack_symbol_sequences_for_kn4,
    _run_sa_homophonic,
    get_dense_kn4,
    greedy_4gram_polish,
    load_naibbe_structure,
    parse_token_known_naibbe,
)
from experiments.hunter_sprints.sprint1 import LOGS_DIR

SEED = 42
BENCH_RESTARTS = 12
BENCH_SA_STEPS = 16000


# ---------------------------------------------------------------------------
# 1. GPU & Environment Detection (Non-Destructive)
# ---------------------------------------------------------------------------
def inspect_hardware_and_env() -> dict[str, Any]:
    """Run non-destructive nvidia-smi and inspect installed runtime libraries."""
    smi_raw = ""
    smi_ok = False
    cuda_ver = "unknown"
    driver_ver = "unknown"
    gpu_name = "unknown"
    vram_mib = 0
    power_cap_w = "unknown"
    compute_cap = "unknown"

    try:
        p1 = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10, check=False)
        smi_raw = p1.stdout
        smi_ok = p1.returncode == 0
        m_cuda = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*([0-9.]+)", smi_raw)
        if m_cuda:
            cuda_ver = m_cuda.group(1)
        m_drv = re.search(r"(?:Driver|KMD)\s+Version:\s*([0-9.]+)", smi_raw)
        if m_drv:
            driver_ver = m_drv.group(1)

        p2 = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,power.limit,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if p2.returncode == 0 and p2.stdout.strip():
            parts = [x.strip() for x in p2.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 5:
                gpu_name = parts[0]
                driver_ver = parts[1]
                vram_mib = int(float(parts[2]))
                power_cap_w = parts[3]
                compute_cap = parts[4]
        if power_cap_w in ("unknown", "[N/A]", "N/A", ""):
            m_pwr = re.search(r"/\s*(\d+(?:\.\d+)?)\s*W", smi_raw)
            if m_pwr:
                power_cap_w = m_pwr.group(1)
    except Exception as exc:
        smi_raw = f"nvidia-smi failed: {exc}"

    installed = {d.metadata["Name"].lower(): d.version for d in importlib_meta.distributions() if d.metadata["Name"]}
    pkg_list = ["numpy", "scipy", "statsmodels", "polars", "scikit-learn", "numba", "llvmlite", "torch", "cupy", "pytest"]
    pkg_versions = {p: installed.get(p) for p in pkg_list}

    # Exact Stage 2 recommendation based on Turing sm_75 + Windows + Python 3.10 + CUDA 13.4 driver
    # Both cu126 and cu128 PyTorch Windows wheels include native sm_75 kernels and run cleanly on CUDA 13.4 driver.
    rec_index_url = "https://download.pytorch.org/whl/cu126"
    rec_alt_url = "https://download.pytorch.org/whl/cu128"

    return {
        "python_version": sys.version.split()[0],
        "nvidia_smi_ok": smi_ok,
        "gpu_name": gpu_name,
        "driver_version": driver_ver,
        "max_cuda_version": cuda_ver,
        "vram_mib": vram_mib,
        "power_cap_w": power_cap_w,
        "compute_capability": compute_cap,
        "architecture_note": "Turing sm_75 (FP16/FP32 native, 6 GB VRAM)" if compute_cap == "7.5" else f"cc={compute_cap}",
        "packages": pkg_versions,
        "stage2_recommended_torch_index_url": rec_index_url,
        "stage2_alt_torch_index_url": rec_alt_url,
        "stage2_torch_install_cmd": f'.venv\\Scripts\\python.exe -m pip install torch --index-url {rec_index_url}',
        "nvidia_smi_header": "\n".join(smi_raw.splitlines()[:12]),
    }


# ---------------------------------------------------------------------------
# 2. CSR Sparse Matrix Helper for Bit-Exact Fast Incremental Updates
# ---------------------------------------------------------------------------
def _build_csr_from_dense(C: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract non-zero outgoing rows (C[s, :]) and incoming columns (C[:, s]) in CSR format.

    Skipping exact 0.0 entries preserves IEEE-754 addition/subtraction identity while cutting
    per-move work from O(V) to O(nnz_per_symbol).
    """
    V = C.shape[0]
    out_ptr = np.zeros(V + 1, dtype=np.int32)
    out_idx_l: list[int] = []
    out_val_l: list[float] = []
    for i in range(V):
        nz = np.nonzero(C[i])[0]
        for j in nz:
            out_idx_l.append(int(j))
            out_val_l.append(float(C[i, j]))
        out_ptr[i + 1] = len(out_idx_l)

    in_ptr = np.zeros(V + 1, dtype=np.int32)
    in_idx_l: list[int] = []
    in_val_l: list[float] = []
    for j in range(V):
        nz = np.nonzero(C[:, j])[0]
        for i in nz:
            in_idx_l.append(int(i))
            in_val_l.append(float(C[i, j]))
        in_ptr[j + 1] = len(in_idx_l)

    return (
        out_ptr,
        np.asarray(out_idx_l, dtype=np.int32),
        np.asarray(out_val_l, dtype=np.float64),
        in_ptr,
        np.asarray(in_idx_l, dtype=np.int32),
        np.asarray(in_val_l, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# 3. Standalone Numba @njit Inner SA Kernel (Exact Parity with solver_v3._run_sa_homophonic)
# ---------------------------------------------------------------------------
@njit(cache=True)
def _sym_kl_nats_nb(cnt_let: np.ndarray, pi_tgt: np.ndarray, log_pi: np.ndarray, u_tot: float) -> float:
    denom_q = u_tot + 23.0
    acc = 0.0
    for a in range(23):
        q = (cnt_let[a] + 1.0) / denom_q
        if q < 1e-12:
            q = 1e-12
        acc += (q - pi_tgt[a]) * (math.log(q) - log_pi[a])
    return acc


@njit(cache=True)
def _full_score_nb(
    A: np.ndarray,
    m: np.ndarray,
    c_bos: np.ndarray,
    c_eos: np.ndarray,
    L: np.ndarray,
    l_bos: np.ndarray,
    l_eos: np.ndarray,
    cnt_let: np.ndarray,
    pi_tgt: np.ndarray,
    log_pi: np.ndarray,
    u_tot: float,
    lam_uni: float,
) -> float:
    V = len(m)
    ll = 0.0
    for s in range(V):
        ms = m[s]
        for b in range(23):
            ll += A[s, b] * L[ms, b]
        ll += c_bos[s] * l_bos[ms] + c_eos[s] * l_eos[ms]
    if lam_uni > 0.0:
        ll -= lam_uni * u_tot * _sym_kl_nats_nb(cnt_let, pi_tgt, log_pi, u_tot)
    return ll


@njit(cache=True)
def _delta_reassign_ll_nb(
    s: int,
    a_old: int,
    a_new: int,
    A: np.ndarray,
    B: np.ndarray,
    diag_C: np.ndarray,
    c_bos: np.ndarray,
    c_eos: np.ndarray,
    L: np.ndarray,
    l_bos: np.ndarray,
    l_eos: np.ndarray,
) -> float:
    d_out = 0.0
    d_in = 0.0
    for k in range(23):
        d_out += A[s, k] * (L[a_new, k] - L[a_old, k])
        d_in += B[s, k] * (L[k, a_new] - L[k, a_old])
    cs = diag_C[s]
    d_self = 0.0
    if cs != 0.0:
        d_self = cs * (L[a_new, a_new] - L[a_new, a_old] - L[a_old, a_new] + L[a_old, a_old])
    d_be = c_bos[s] * (l_bos[a_new] - l_bos[a_old]) + c_eos[s] * (l_eos[a_new] - l_eos[a_old])
    return d_out + d_in + d_self + d_be


@njit(cache=True)
def _delta_kl_nb(
    us: float,
    a_old: int,
    a_new: int,
    cnt_let: np.ndarray,
    pi_tgt: np.ndarray,
    log_pi: np.ndarray,
    u_tot: float,
    lam_uni: float,
) -> float:
    if lam_uni <= 0.0 or us == 0.0:
        return 0.0
    denom_q = u_tot + 23.0
    qo0 = (cnt_let[a_old] + 1.0) / denom_q
    qo1 = (cnt_let[a_old] - us + 1.0) / denom_q
    if qo1 < 1e-12:
        qo1 = 1e-12
    qn0 = (cnt_let[a_new] + 1.0) / denom_q
    qn1 = (cnt_let[a_new] + us + 1.0) / denom_q
    po = pi_tgt[a_old]
    lpo = log_pi[a_old]
    pn = pi_tgt[a_new]
    lpn = log_pi[a_new]
    d_sym = (
        (qo1 - po) * (math.log(qo1) - lpo) - (qo0 - po) * (math.log(qo0) - lpo)
        + (qn1 - pn) * (math.log(qn1) - lpn) - (qn0 - pn) * (math.log(qn0) - lpn)
    )
    return -lam_uni * u_tot * d_sym


@njit(cache=True)
def _apply_move_csr_nb(
    s: int,
    a_old: int,
    a_new: int,
    A: np.ndarray,
    B: np.ndarray,
    cnt_let: np.ndarray,
    m: np.ndarray,
    u: np.ndarray,
    out_ptr: np.ndarray,
    out_idx: np.ndarray,
    out_val: np.ndarray,
    in_ptr: np.ndarray,
    in_idx: np.ndarray,
    in_val: np.ndarray,
) -> None:
    # A[:, a_old] -= C[:, s]; A[:, a_new] += C[:, s]  (non-zero rows i where C[i, s] != 0)
    for p in range(in_ptr[s], in_ptr[s + 1]):
        i = in_idx[p]
        v = in_val[p]
        A[i, a_old] -= v
        A[i, a_new] += v
    # B[:, a_old] -= C[s, :]; B[:, a_new] += C[s, :]  (non-zero cols j where C[s, j] != 0)
    for p in range(out_ptr[s], out_ptr[s + 1]):
        j = out_idx[p]
        v = out_val[p]
        B[j, a_old] -= v
        B[j, a_new] += v
    cnt_let[a_old] -= u[s]
    cnt_let[a_new] += u[s]
    m[s] = a_new


@njit(cache=True)
def _run_sa_homophonic_core_njit(
    out_ptr: np.ndarray,
    out_idx: np.ndarray,
    out_val: np.ndarray,
    in_ptr: np.ndarray,
    in_idx: np.ndarray,
    in_val: np.ndarray,
    diag_C: np.ndarray,
    u: np.ndarray,
    c_bos: np.ndarray,
    c_eos: np.ndarray,
    L: np.ndarray,
    l_bos: np.ndarray,
    l_eos: np.ndarray,
    pi_tgt: np.ndarray,
    m_init: np.ndarray,
    active_syms: np.ndarray,
    r_type: np.ndarray,
    r_acc: np.ndarray,
    r_s1: np.ndarray,
    r_s2: np.ndarray,
    r_a: np.ndarray,
    r_b: np.ndarray,
    sa_steps: int,
    lam_uni: float,
    t_start: float,
    t_end: float,
    bijective: bool,
) -> tuple[np.ndarray, float]:
    """Exact Numba @njit counterpart of solver_v3._run_sa_homophonic (strict IEEE-754 parity)."""
    V = len(u)
    m = m_init.copy()
    if len(active_syms) < 2:
        return m, 0.0

    # Initialize A (C_out_let), B (C_in_let), cnt_let via CSR
    A = np.zeros((V, 23), dtype=np.float64)
    B = np.zeros((V, 23), dtype=np.float64)
    for i in range(V):
        mi = m[i]
        for p in range(out_ptr[i], out_ptr[i + 1]):
            j = out_idx[p]
            val = out_val[p]
            A[i, m[j]] += val
            B[j, mi] += val

    cnt_let = np.zeros(23, dtype=np.float64)
    u_tot = 0.0
    for s in range(V):
        cnt_let[m[s]] += u[s]
        u_tot += u[s]
    if u_tot < 1.0:
        u_tot = 1.0

    log_pi = np.empty(23, dtype=np.float64)
    for a in range(23):
        pv = pi_tgt[a]
        log_pi[a] = math.log(pv if pv > 1e-12 else 1e-12)
    denom_q = u_tot + 23.0

    cur_sc = _full_score_nb(A, m, c_bos, c_eos, L, l_bos, l_eos, cnt_let, pi_tgt, log_pi, u_tot, lam_uni)
    best_sc = cur_sc
    best_m = m.copy()

    ratio_t = t_end / t_start
    if ratio_t < 1e-6:
        ratio_t = 1e-6
    cool = math.log(ratio_t) / (sa_steps if sa_steps > 1 else 1)

    # Scratch arrays for cluster swaps (zero per-step heap allocations!)
    sa_buf = np.empty(len(active_syms), dtype=np.int32)
    sb_buf = np.empty(len(active_syms), dtype=np.int32)
    touched = np.zeros(V, dtype=np.uint8)
    m_new_buf = np.empty(V, dtype=np.int32)

    for step in range(sa_steps):
        temp = t_start * math.exp(cool * step)
        if bijective:
            s1 = r_s1[step]
            s2 = r_s2[step]
            if s1 == s2:
                continue
            a1 = m[s1]
            a2 = m[s2]
            if a1 == a2:
                continue
            d1 = _delta_reassign_ll_nb(s1, a1, a2, A, B, diag_C, c_bos, c_eos, L, l_bos, l_eos)
            _apply_move_csr_nb(s1, a1, a2, A, B, cnt_let, m, u, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
            d2 = _delta_reassign_ll_nb(s2, a2, a1, A, B, diag_C, c_bos, c_eos, L, l_bos, l_eos)
            d = d1 + d2
            ra = r_acc[step]
            if ra < 1e-300:
                ra = 1e-300
            if d >= 0.0 or (temp > 1e-6 and math.log(ra) * temp < d):
                _apply_move_csr_nb(s2, a2, a1, A, B, cnt_let, m, u, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
                cur_sc += d
                if cur_sc > best_sc:
                    best_sc = cur_sc
                    for k_i in range(V):
                        best_m[k_i] = m[k_i]
            else:
                _apply_move_csr_nb(s1, a2, a1, A, B, cnt_let, m, u, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
            continue

        rt = r_type[step]
        if rt < 0.72:
            s = r_s1[step]
            a_old = m[s]
            a_new = r_a[step]
            if a_new == a_old:
                continue
            d = _delta_reassign_ll_nb(s, a_old, a_new, A, B, diag_C, c_bos, c_eos, L, l_bos, l_eos) + _delta_kl_nb(
                u[s], a_old, a_new, cnt_let, pi_tgt, log_pi, u_tot, lam_uni
            )
            ra = r_acc[step]
            if ra < 1e-300:
                ra = 1e-300
            if d >= 0.0 or (temp > 1e-6 and math.log(ra) * temp < d):
                _apply_move_csr_nb(s, a_old, a_new, A, B, cnt_let, m, u, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
                cur_sc += d
                if cur_sc > best_sc:
                    best_sc = cur_sc
                    for k_i in range(V):
                        best_m[k_i] = m[k_i]
        elif rt < 0.96 or V > 520:
            s1 = r_s1[step]
            s2 = r_s2[step]
            if s1 == s2:
                continue
            a1 = m[s1]
            a2 = m[s2]
            if a1 == a2:
                continue
            d1 = _delta_reassign_ll_nb(s1, a1, a2, A, B, diag_C, c_bos, c_eos, L, l_bos, l_eos) + _delta_kl_nb(
                u[s1], a1, a2, cnt_let, pi_tgt, log_pi, u_tot, lam_uni
            )
            _apply_move_csr_nb(s1, a1, a2, A, B, cnt_let, m, u, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
            d2 = _delta_reassign_ll_nb(s2, a2, a1, A, B, diag_C, c_bos, c_eos, L, l_bos, l_eos) + _delta_kl_nb(
                u[s2], a2, a1, cnt_let, pi_tgt, log_pi, u_tot, lam_uni
            )
            d = d1 + d2
            ra = r_acc[step]
            if ra < 1e-300:
                ra = 1e-300
            if d >= 0.0 or (temp > 1e-6 and math.log(ra) * temp < d):
                _apply_move_csr_nb(s2, a2, a1, A, B, cnt_let, m, u, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
                cur_sc += d
                if cur_sc > best_sc:
                    best_sc = cur_sc
                    for k_i in range(V):
                        best_m[k_i] = m[k_i]
            else:
                _apply_move_csr_nb(s1, a2, a1, A, B, cnt_let, m, u, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
        else:
            # Exact O(nnz(S_a u S_b)) 2-letter cluster swap (algebraically identical to Mn.T @ C @ Mn)
            a = r_a[step]
            b = r_b[step]
            if a == b:
                continue
            n_sa = 0
            n_sb = 0
            for idx_i in range(len(active_syms)):
                sym = active_syms[idx_i]
                ms = m[sym]
                if ms == a:
                    sa_buf[n_sa] = sym
                    n_sa += 1
                elif ms == b:
                    sb_buf[n_sb] = sym
                    n_sb += 1
            if n_sa == 0 and n_sb == 0:
                continue

            for k_i in range(V):
                m_new_buf[k_i] = m[k_i]
            for k_i in range(n_sa):
                sym = sa_buf[k_i]
                m_new_buf[sym] = b
                touched[sym] = 1
            for k_i in range(n_sb):
                sym = sb_buf[k_i]
                m_new_buf[sym] = a
                touched[sym] = 1

            d_ll = 0.0
            d_be = 0.0
            du_a = 0.0
            du_b = 0.0
            for k_i in range(n_sa):
                sym = sa_buf[k_i]
                du_a += u[sym]
                d_be += c_bos[sym] * (l_bos[b] - l_bos[a]) + c_eos[sym] * (l_eos[b] - l_eos[a])
                for p in range(out_ptr[sym], out_ptr[sym + 1]):
                    v = out_idx[p]
                    d_ll += out_val[p] * (L[b, m_new_buf[v]] - L[a, m[v]])
                for p in range(in_ptr[sym], in_ptr[sym + 1]):
                    u_src = in_idx[p]
                    if touched[u_src] == 0:
                        d_ll += in_val[p] * (L[m[u_src], b] - L[m[u_src], a])
            for k_i in range(n_sb):
                sym = sb_buf[k_i]
                du_b += u[sym]
                d_be += c_bos[sym] * (l_bos[a] - l_bos[b]) + c_eos[sym] * (l_eos[a] - l_eos[b])
                for p in range(out_ptr[sym], out_ptr[sym + 1]):
                    v = out_idx[p]
                    d_ll += out_val[p] * (L[a, m_new_buf[v]] - L[b, m[v]])
                for p in range(in_ptr[sym], in_ptr[sym + 1]):
                    u_src = in_idx[p]
                    if touched[u_src] == 0:
                        d_ll += in_val[p] * (L[m[u_src], a] - L[m[u_src], b])

            for k_i in range(n_sa):
                touched[sa_buf[k_i]] = 0
            for k_i in range(n_sb):
                touched[sb_buf[k_i]] = 0

            d_kl = 0.0
            if lam_uni > 0.0:
                qa0 = (cnt_let[a] + 1.0) / denom_q
                qa1 = (cnt_let[a] - du_a + du_b + 1.0) / denom_q
                if qa1 < 1e-12:
                    qa1 = 1e-12
                qb0 = (cnt_let[b] + 1.0) / denom_q
                qb1 = (cnt_let[b] - du_b + du_a + 1.0) / denom_q
                if qb1 < 1e-12:
                    qb1 = 1e-12
                pa_v = pi_tgt[a]
                lpa = log_pi[a]
                pb_v = pi_tgt[b]
                lpb = log_pi[b]
                d_kl = -lam_uni * u_tot * (
                    (qa1 - pa_v) * (math.log(qa1) - lpa) - (qa0 - pa_v) * (math.log(qa0) - lpa)
                    + (qb1 - pb_v) * (math.log(qb1) - lpb) - (qb0 - pb_v) * (math.log(qb0) - lpb)
                )

            d = d_ll + d_be + d_kl
            ra = r_acc[step]
            if ra < 1e-300:
                ra = 1e-300
            if d >= 0.0 or (temp > 1e-6 and math.log(ra) * temp < d):
                for k_i in range(n_sa):
                    sym = sa_buf[k_i]
                    for p in range(in_ptr[sym], in_ptr[sym + 1]):
                        i = in_idx[p]
                        v = in_val[p]
                        A[i, a] -= v
                        A[i, b] += v
                    for p in range(out_ptr[sym], out_ptr[sym + 1]):
                        j = out_idx[p]
                        v = out_val[p]
                        B[j, a] -= v
                        B[j, b] += v
                    m[sym] = b
                for k_i in range(n_sb):
                    sym = sb_buf[k_i]
                    for p in range(in_ptr[sym], in_ptr[sym + 1]):
                        i = in_idx[p]
                        v = in_val[p]
                        A[i, b] -= v
                        A[i, a] += v
                    for p in range(out_ptr[sym], out_ptr[sym + 1]):
                        j = out_idx[p]
                        v = out_val[p]
                        B[j, b] -= v
                        B[j, a] += v
                    m[sym] = a
                cnt_let[a] = cnt_let[a] - du_a + du_b
                cnt_let[b] = cnt_let[b] - du_b + du_a
                cur_sc += d
                if cur_sc > best_sc:
                    best_sc = cur_sc
                    for k_i in range(V):
                        best_m[k_i] = m[k_i]

    # Final deterministic greedy 1-symbol coordinate ascent pass on best_m (non-bijective)
    if not bijective:
        for k_i in range(V):
            m[k_i] = best_m[k_i]
        A.fill(0.0)
        B.fill(0.0)
        for i in range(V):
            mi = m[i]
            for p in range(out_ptr[i], out_ptr[i + 1]):
                j = out_idx[p]
                val = out_val[p]
                A[i, m[j]] += val
                B[j, mi] += val
        cnt_let.fill(0.0)
        for s in range(V):
            cnt_let[m[s]] += u[s]

        ll_vec = np.empty(23, dtype=np.float64)
        for _pass in range(3):
            imp = False
            for idx_i in range(len(active_syms)):
                s = active_syms[idx_i]
                a_old = m[s]
                us = u[s]
                cs = diag_C[s]
                for c in range(23):
                    d_o = 0.0
                    d_i = 0.0
                    for k in range(23):
                        d_o += L[c, k] * A[s, k]
                        d_i += L[k, c] * B[s, k]
                    val = d_o + d_i + cs * (L[c, c] - L[c, a_old] - L[a_old, c]) + c_bos[s] * l_bos[c] + c_eos[s] * l_eos[c]
                    if lam_uni > 0.0 and us > 0.0:
                        bc = cnt_let[c] - (us if c == a_old else 0.0)
                        q0 = (bc + 1.0) / denom_q
                        if q0 < 1e-12:
                            q0 = 1e-12
                        q1 = (bc + us + 1.0) / denom_q
                        val -= lam_uni * u_tot * ((q1 - pi_tgt[c]) * (math.log(q1) - log_pi[c]) - (q0 - pi_tgt[c]) * (math.log(q0) - log_pi[c]))
                    ll_vec[c] = val
                a_new = 0
                best_v = ll_vec[0]
                for c in range(1, 23):
                    if ll_vec[c] > best_v:
                        best_v = ll_vec[c]
                        a_new = c
                if a_new != a_old and ll_vec[a_new] > ll_vec[a_old] + 1e-6:
                    _apply_move_csr_nb(s, a_old, a_new, A, B, cnt_let, m, u, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
                    imp = True
            if not imp:
                break
        for k_i in range(V):
            best_m[k_i] = m[k_i]
        best_sc = _full_score_nb(A, best_m, c_bos, c_eos, L, l_bos, l_eos, cnt_let, pi_tgt, log_pi, u_tot, lam_uni)

    return best_m, best_sc


def run_sa_homophonic_numba_wrapper(
    csr: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    diag_C: np.ndarray,
    u: np.ndarray,
    c_bos: np.ndarray,
    c_eos: np.ndarray,
    L: np.ndarray,
    l_bos: np.ndarray,
    l_eos: np.ndarray,
    pi_tgt: np.ndarray,
    m_init: np.ndarray,
    active_syms: np.ndarray,
    rng: np.random.Generator,
    *,
    sa_steps: int,
    lam_uni: float,
    t_start: float = 2.5,
    t_end: float = 0.02,
    bijective: bool = False,
) -> tuple[np.ndarray, float]:
    """Match solver_v3._run_sa_homophonic's exact RNG draw sequence before calling @njit kernel."""
    act_w = np.sqrt(np.maximum(u[active_syms], 1.0))
    act_p = act_w / act_w.sum()
    r_type = rng.random(sa_steps)
    r_acc = rng.random(sa_steps)
    r_s1 = rng.choice(active_syms, size=sa_steps, p=act_p).astype(np.int32)
    r_s2 = rng.choice(active_syms, size=sa_steps, p=act_p).astype(np.int32)
    r_a = rng.integers(0, K23, size=sa_steps).astype(np.int32)
    r_b = rng.integers(0, K23, size=sa_steps).astype(np.int32)

    out_ptr, out_idx, out_val, in_ptr, in_idx, in_val = csr
    return _run_sa_homophonic_core_njit(
        out_ptr, out_idx, out_val, in_ptr, in_idx, in_val,
        diag_C, u, c_bos, c_eos, L, l_bos, l_eos, pi_tgt,
        m_init.astype(np.int32), active_syms.astype(np.int32),
        r_type, r_acc, r_s1, r_s2, r_a, r_b,
        int(sa_steps), float(lam_uni), float(t_start), float(t_end), bool(bijective),
    )


# ---------------------------------------------------------------------------
# 4. Bonus Stage-2 Prototype: Numba @njit greedy_4gram_polish
# ---------------------------------------------------------------------------
@njit(cache=True)
def _greedy_4gram_polish_core_njit(
    m_init: np.ndarray,
    use_syms: np.ndarray,
    i0: np.ndarray,
    i1: np.ndarray,
    i2: np.ndarray,
    i3: np.ndarray,
    occ_ptr: np.ndarray,
    occ_pos: np.ndarray,
    kn4_tbl: np.ndarray,
    uni_counts: np.ndarray,
    pi_23: np.ndarray,
    use_kl: bool,
    lam_uni_bits: float,
    n_passes: int,
) -> tuple[np.ndarray, float]:
    """Exact Numba @njit counterpart of non-bijective solver_v3.greedy_4gram_polish."""
    m = m_init.copy()
    V = len(m)
    n = len(i0)
    ext = np.empty(V + 2, dtype=np.int32)
    for k in range(V):
        ext[k] = m[k]
    ext[V] = SYM_PAD
    ext[V + 1] = SYM_EOS

    tot_lp = 0.0
    for pos in range(n):
        tot_lp += float(kn4_tbl[ext[i0[pos]], ext[i1[pos]], ext[i2[pos]], ext[i3[pos]]])

    cnt_let = np.zeros(23, dtype=np.float64)
    u_tot = 1.0
    log_pi = np.zeros(23, dtype=np.float64)
    if use_kl:
        u_sum = 0.0
        for s in range(V):
            cnt_let[m[s]] += uni_counts[s]
            u_sum += uni_counts[s]
        u_tot = u_sum if u_sum > 1.0 else 1.0
        for a in range(23):
            pv = pi_23[a]
            log_pi[a] = math.log(pv if pv > 1e-12 else 1e-12)
    denom_q = u_tot + 23.0

    cand_raw = np.empty(23, dtype=np.float64)

    for _p in range(n_passes):
        improved = False
        for u_idx in range(len(use_syms)):
            s = use_syms[u_idx]
            p_start = occ_ptr[u_idx]
            p_end = occ_ptr[u_idx + 1]
            if p_start >= p_end:
                continue
            for c in range(23):
                cand_raw[c] = 0.0

            # Single-pass accumulation across all 23 candidate letters (zero temp arrays!)
            for op in range(p_start, p_end):
                pos = occ_pos[op]
                s0 = i0[pos]
                s1 = i1[pos]
                s2 = i2[pos]
                s3 = i3[pos]
                m0 = s0 == s
                m1 = s1 == s
                m2 = s2 == s
                m3 = s3 == s
                x0 = ext[s0]
                x1 = ext[s1]
                x2 = ext[s2]
                x3 = ext[s3]
                for c in range(23):
                    t0 = c if m0 else x0
                    t1 = c if m1 else x1
                    t2 = c if m2 else x2
                    t3 = c if m3 else x3
                    cand_raw[c] += float(kn4_tbl[t0, t1, t2, t3])

            old_l = m[s]
            old_raw = cand_raw[old_l]
            us = uni_counts[s] if use_kl else 0.0

            # Compute base symmetric KL term if regularizer is active
            base_kl_sum = 0.0
            if use_kl and lam_uni_bits > 0.0 and us > 0.0:
                for a in range(23):
                    ca = cnt_let[a] - (us if a == old_l else 0.0)
                    qa = (ca + 1.0) / denom_q
                    if qa < 1e-12:
                        qa = 1e-12
                    base_kl_sum += (qa - pi_23[a]) * (math.log(qa) - log_pi[a])

            best_l = old_l
            best_val = -1e18
            best_raw = old_raw
            old_obj = old_raw

            for c in range(23):
                val = cand_raw[c]
                if use_kl and lam_uni_bits > 0.0 and us > 0.0:
                    ca0 = cnt_let[c] - (us if c == old_l else 0.0)
                    ca1 = ca0 + us
                    q0 = (ca0 + 1.0) / denom_q
                    if q0 < 1e-12:
                        q0 = 1e-12
                    q1 = (ca1 + 1.0) / denom_q
                    if q1 < 1e-12:
                        q1 = 1e-12
                    pa = pi_23[c]
                    lpa = log_pi[c]
                    kl_c = base_kl_sum - (q0 - pa) * (math.log(q0) - lpa) + (q1 - pa) * (math.log(q1) - lpa)
                    val -= lam_uni_bits * u_tot * kl_c
                if c == old_l:
                    old_obj = val
                if val > best_val:
                    best_val = val
                    best_l = c
                    best_raw = cand_raw[c]

            if best_l != old_l and best_val > old_obj + 1e-4:
                if use_kl:
                    cnt_let[old_l] -= us
                    cnt_let[best_l] += us
                ext[s] = best_l
                m[s] = best_l
                tot_lp += (best_raw - old_raw)
                improved = True
        if not improved:
            break

    return m, -tot_lp / float(n)


def greedy_4gram_polish_numba(
    m_init: np.ndarray,
    active_syms: np.ndarray,
    seqs: Sequence[Sequence[int]],
    kn4_tbl: np.ndarray,
    *,
    word_mode: bool,
    n_passes: int = 2,
    uni_counts: np.ndarray | None = None,
    pi_23: np.ndarray | None = None,
    lam_uni_bits: float = 0.05,
    max_syms: int = 180,
) -> tuple[np.ndarray, float]:
    V = len(m_init)
    a0, a1, a2, a3, n_arr = _pack_symbol_sequences_for_kn4(seqs, word_mode=word_mode)
    n = int(n_arr[0])
    i0 = np.where(a0 == -2, V, np.where(a0 == -1, V + 1, a0)).astype(np.int32)
    i1 = np.where(a1 == -2, V, np.where(a1 == -1, V + 1, a1)).astype(np.int32)
    i2 = np.where(a2 == -2, V, np.where(a2 == -1, V + 1, a2)).astype(np.int32)
    i3 = np.where(a3 == -2, V, np.where(a3 == -1, V + 1, a3)).astype(np.int32)

    use_syms = active_syms[:max_syms].astype(np.int32)
    occ: dict[int, list[int]] = {int(s): [] for s in use_syms}
    use_set = set(occ.keys())
    for pos in range(n):
        s0, s1, s2, s3 = int(i0[pos]), int(i1[pos]), int(i2[pos]), int(i3[pos])
        seen: set[int] = set()
        if s0 in use_set:
            occ[s0].append(pos)
            seen.add(s0)
        if s1 in use_set and s1 not in seen:
            occ[s1].append(pos)
            seen.add(s1)
        if s2 in use_set and s2 not in seen:
            occ[s2].append(pos)
            seen.add(s2)
        if s3 in use_set and s3 not in seen:
            occ[s3].append(pos)

    occ_ptr = np.zeros(len(use_syms) + 1, dtype=np.int32)
    occ_pos_l: list[int] = []
    for idx_i, s in enumerate(use_syms):
        occ_pos_l.extend(occ[int(s)])
        occ_ptr[idx_i + 1] = len(occ_pos_l)
    occ_pos = np.asarray(occ_pos_l, dtype=np.int32)

    use_kl = (uni_counts is not None) and (pi_23 is not None) and (lam_uni_bits > 0.0)
    u_arr = uni_counts.astype(np.float64) if uni_counts is not None else np.zeros(V, dtype=np.float64)
    p_arr = pi_23.astype(np.float64) if pi_23 is not None else np.full(23, 1.0 / 23.0, dtype=np.float64)
    return _greedy_4gram_polish_core_njit(
        m_init.astype(np.int32), use_syms, i0, i1, i2, i3, occ_ptr, occ_pos,
        kn4_tbl, u_arr, p_arr, bool(use_kl), float(lam_uni_bits), int(n_passes),
    )


# ---------------------------------------------------------------------------
# 5. Build Real S3_naibbe_2025_official B2b Problem & Run Parity + Speed Benchmark
# ---------------------------------------------------------------------------
def build_s3_b2b_problem(n_match: int, seed: int = SEED) -> dict[str, Any]:
    """Build exact B2b bigram count matrix (C, u, active_syms, tr_seqs, L, pi_tgt) from S3_naibbe_2025_official."""
    pliny = load_control_corpus("latin_herbal_pliny_nh20").tokens
    lm = load_all_disjoint_lms(include_optional_third=False)["latin_celsus_v"]
    corp = generate_s3_labeled(pliny, n_match=n_match, seed=seed, language="Latin", corpus_id="S3_naibbe_2025_official")
    tr_c, _te_c, _tr_g, _te_g = split_train_test_lines(corp.lines, corp.gt_line_plaintexts, train_frac=0.80)

    ns = load_naibbe_structure()
    p_cache: dict[str, list[tuple[tuple[tuple[str, str], ...], float]]] = {}

    def _get_p(w: str):
        if w not in p_cache:
            p_cache[w] = parse_token_known_naibbe(w, ns, allow_compound=True)
        return p_cache[w]

    tr_parsed = [[_get_p(w) for w in ln] for ln in tr_c]
    sym_cnt: Counter[tuple[str, str]] = Counter()
    for ln_p in tr_parsed:
        for ps in ln_p:
            if ps:
                for s in ps[0][0]:
                    sym_cnt[s] += 1
    vocab_s = [s for s, _ in sym_cnt.most_common()]
    sym2id = {s: i for i, s in enumerate(vocab_s)}
    V = len(vocab_s)

    C = np.zeros((V, V), dtype=np.float64)
    u = np.zeros(V, dtype=np.float64)
    tr_seqs: list[list[int]] = []
    for ln_p in tr_parsed:
        seq: list[int] = []
        for ps in ln_p:
            if not ps:
                if len(seq) >= 2:
                    tr_seqs.append(seq)
                seq = []
                continue
            ids = [sym2id[s] for s in ps[0][0] if s in sym2id]
            seq.extend(ids)
        if seq:
            tr_seqs.append(seq)
            for s in seq:
                u[s] += 1.0
            for i in range(len(seq) - 1):
                C[seq[i], seq[i + 1]] += 1.0

    n_tr_tok = sum(len(ln) for ln in tr_c)
    msc = 5 if n_tr_tok >= 3000 else 3
    act_mask = u >= msc
    active = np.argsort(-u)
    active = active[act_mask[active]][:420].astype(np.int32)

    return {
        "n_match": n_match,
        "V": V,
        "n_active": int(len(active)),
        "nnz_C": int(np.count_nonzero(C)),
        "density_pct": round(100.0 * np.count_nonzero(C) / max(1, V * V), 2),
        "C": C,
        "u": u,
        "c_bos": np.zeros(V, dtype=np.float64),
        "c_eos": np.zeros(V, dtype=np.float64),
        "L": lm.log_T_stream.copy(),
        "l_bos": np.zeros(K23, dtype=np.float64),
        "l_eos": np.zeros(K23, dtype=np.float64),
        "pi_tgt": lm.pi_23.copy(),
        "active_syms": active,
        "tr_seqs": tr_seqs,
        "kn4_tbl": get_dense_kn4(lm, word_mode=False),
    }


def run_benchmark() -> dict[str, Any]:
    hw = inspect_hardware_and_env()
    results_by_scale: dict[str, Any] = {}

    # Warm-up JIT compilation on a tiny synthetic matrix to isolate cold compile time
    t_jit0 = time.perf_counter()
    tiny_C = np.eye(10, dtype=np.float64) + 1.0
    tiny_csr = _build_csr_from_dense(tiny_C)
    tiny_u = np.full(10, 5.0, dtype=np.float64)
    tiny_z = np.zeros(10, dtype=np.float64)
    tiny_L = np.full((23, 23), -3.0, dtype=np.float64)
    tiny_pi = np.full(23, 1.0 / 23.0, dtype=np.float64)
    tiny_m0 = np.arange(10, dtype=np.int32) % 23
    tiny_act = np.arange(10, dtype=np.int32)
    run_sa_homophonic_numba_wrapper(
        tiny_csr, np.diag(tiny_C).copy(), tiny_u, tiny_z, tiny_z, tiny_L, np.zeros(23), np.zeros(23),
        tiny_pi, tiny_m0, tiny_act, np.random.default_rng(1), sa_steps=50, lam_uni=0.75,
    )
    sa_jit_compile_sec = time.perf_counter() - t_jit0

    t_pjit0 = time.perf_counter()
    tiny_kn4 = np.zeros((24, 24, 24, 24), dtype=np.float32)
    greedy_4gram_polish_numba(
        tiny_m0, tiny_act, [[0, 1, 2, 3, 4]], tiny_kn4, word_mode=False,
        n_passes=1, uni_counts=tiny_u, pi_23=tiny_pi, lam_uni_bits=1.2, max_syms=10,
    )
    polish_jit_compile_sec = time.perf_counter() - t_pjit0

    for scale in (1200, 6000):
        prob = build_s3_b2b_problem(scale, seed=SEED)
        C = prob["C"]
        u = prob["u"]
        cb, ce = prob["c_bos"], prob["c_eos"]
        L = prob["L"]
        lb, le = prob["l_bos"], prob["l_eos"]
        pi_tgt = prob["pi_tgt"]
        active = prob["active_syms"]
        diag_C = np.diag(C).copy()
        csr = _build_csr_from_dense(C)

        # Prepare 12 deterministic initial mappings + RNG seeds
        master_rng = np.random.default_rng(SEED + scale)
        m_inits = [_freq_tier_init(u, pi_tgt, np.random.default_rng(int(master_rng.integers(0, 2**31 - 1)))) for _ in range(BENCH_RESTARTS)]
        sa_seeds = [int(master_rng.integers(0, 2**31 - 1)) for _ in range(BENCH_RESTARTS)]

        # 1. Pure NumPy baseline (actual locked solver_v3._run_sa_homophonic)
        np_results: list[tuple[np.ndarray, float]] = []
        t0 = time.perf_counter()
        for r in range(BENCH_RESTARTS):
            m_np, sc_np = _run_sa_homophonic(
                C, u, cb, ce, L, lb, le, pi_tgt, m_inits[r], active,
                np.random.default_rng(sa_seeds[r]),
                sa_steps=BENCH_SA_STEPS, lam_uni=0.75, bijective=False,
            )
            np_results.append((m_np, sc_np))
        t_np = time.perf_counter() - t0

        # 2. Numba @njit CSR benchmark (same exact inputs & RNG sequences)
        nb_results: list[tuple[np.ndarray, float]] = []
        t1 = time.perf_counter()
        for r in range(BENCH_RESTARTS):
            m_nb, sc_nb = run_sa_homophonic_numba_wrapper(
                csr, diag_C, u, cb, ce, L, lb, le, pi_tgt, m_inits[r], active,
                np.random.default_rng(sa_seeds[r]),
                sa_steps=BENCH_SA_STEPS, lam_uni=0.75, bijective=False,
            )
            nb_results.append((m_nb, sc_nb))
        t_nb = time.perf_counter() - t1

        # Exact parity check across all 12 restarts!
        diffs = [abs(sc_nb - sc_np) for (_, sc_np), (_, sc_nb) in zip(np_results, nb_results)]
        max_diff = float(max(diffs))
        n_exact_m = sum(1 for (m_np, _), (m_nb, _) in zip(np_results, nb_results) if np.array_equal(m_np, m_nb))
        assert max_diff < 1e-9, f"SA objective parity failed at N={scale}: max_diff={max_diff}"

        # 3. Bonus greedy_4gram_polish parity & speedup check (3 restarts)
        n_pol_runs = 3
        pol_np_res = []
        tp0 = time.perf_counter()
        for r in range(n_pol_runs):
            pol_np_res.append(
                greedy_4gram_polish(
                    nb_results[r][0], active, prob["tr_seqs"], prob["kn4_tbl"],
                    word_mode=False, bijective=False, n_passes=2,
                    uni_counts=u, pi_23=pi_tgt, lam_uni_bits=1.20, max_syms=180,
                )
            )
        t_pol_np = time.perf_counter() - tp0

        pol_nb_res = []
        tp1 = time.perf_counter()
        for r in range(n_pol_runs):
            pol_nb_res.append(
                greedy_4gram_polish_numba(
                    nb_results[r][0], active, prob["tr_seqs"], prob["kn4_tbl"],
                    word_mode=False, n_passes=2,
                    uni_counts=u, pi_23=pi_tgt, lam_uni_bits=1.20, max_syms=180,
                )
            )
        t_pol_nb = time.perf_counter() - tp1

        pol_diffs = [abs(b_nb - b_np) for (_, b_np), (_, b_nb) in zip(pol_np_res, pol_nb_res)]
        pol_max_diff = float(max(pol_diffs))
        pol_exact_m = sum(1 for (m_np, _), (m_nb, _) in zip(pol_np_res, pol_nb_res) if np.array_equal(m_np, m_nb))
        assert pol_max_diff < 1e-9, f"4-gram polish parity failed at N={scale}: max_diff={pol_max_diff}"

        total_sa_steps = BENCH_RESTARTS * BENCH_SA_STEPS
        results_by_scale[f"N_{scale}"] = {
            "n_match": scale,
            "V_symbols": prob["V"],
            "n_active_symbols": prob["n_active"],
            "nnz_C": prob["nnz_C"],
            "C_density_pct": prob["density_pct"],
            "sa_benchmark": {
                "n_restarts": BENCH_RESTARTS,
                "sa_steps_per_restart": BENCH_SA_STEPS,
                "total_steps": total_sa_steps,
                "numpy_sec": round(t_np, 4),
                "numba_sec": round(t_nb, 4),
                "speedup_x": round(t_np / max(1e-9, t_nb), 2),
                "numpy_steps_per_sec": round(total_sa_steps / max(1e-9, t_np), 1),
                "numba_steps_per_sec": round(total_sa_steps / max(1e-9, t_nb), 1),
                "max_abs_obj_diff": max_diff,
                "parity_pass_lt_1e9": bool(max_diff < 1e-9),
                "exact_map_match": f"{n_exact_m}/{BENCH_RESTARTS}",
                "sample_best_score_np": round(float(np_results[0][1]), 6),
                "sample_best_score_nb": round(float(nb_results[0][1]), 6),
            },
            "polish_4gram_benchmark": {
                "n_runs": n_pol_runs,
                "numpy_sec": round(t_pol_np, 4),
                "numba_sec": round(t_pol_nb, 4),
                "speedup_x": round(t_pol_np / max(1e-9, t_pol_nb), 2),
                "max_abs_bpc_diff": pol_max_diff,
                "parity_pass_lt_1e9": bool(pol_max_diff < 1e-9),
                "exact_map_match": f"{pol_exact_m}/{n_pol_runs}",
                "sample_bpc_np": round(float(pol_np_res[0][1]), 6),
                "sample_bpc_nb": round(float(pol_nb_res[0][1]), 6),
            },
            "combined_stage2_unit_est": {
                "numpy_sa_plus_polish_sec": round(t_np + t_pol_np, 4),
                "numba_sa_plus_polish_sec": round(t_nb + t_pol_nb, 4),
                "combined_speedup_x": round((t_np + t_pol_np) / max(1e-9, t_nb + t_pol_nb), 2),
            },
        }

    return {
        "benchmark": "HW_Accel_Numba_FastE5_Readiness",
        "seed": SEED,
        "hardware": hw,
        "jit_compile_cold_sec": {
            "sa_kernel": round(sa_jit_compile_sec, 3),
            "polish_4gram_kernel": round(polish_jit_compile_sec, 3),
        },
        "benchmarks": results_by_scale,
    }


def format_report_stdout(payload: dict[str, Any]) -> str:
    hw = payload["hardware"]
    lines: list[str] = [
        "==========================================================================================================",
        "HUNTER SPRINT 1 — HARDWARE BOOST & FAST-E5 READINESS BENCHMARK",
        f"Seed: {payload['seed']} | Python: {hw['python_version']} | Numba: {hw['packages']['numba']} | NumPy: {hw['packages']['numpy']}",
        "==========================================================================================================",
        "",
        "--- 1. GPU & CUDA READINESS (nvidia-smi, non-destructive) ---",
        f"  GPU Name          : {hw['gpu_name']} ({hw['architecture_note']})",
        f"  VRAM / Power Cap  : {hw['vram_mib']} MiB / {hw['power_cap_w']} W",
        f"  Driver Version    : {hw['driver_version']}",
        f"  Max CUDA Version  : {hw['max_cuda_version']}",
        f"  Installed Stack   : {hw['packages']}",
        f"  Stage 2 Torch URL : {hw['stage2_recommended_torch_index_url']} (alt: {hw['stage2_alt_torch_index_url']})",
        f"  Stage 2 Install   : {hw['stage2_torch_install_cmd']}   [NOT installed in Sprint 1]",
        "",
        "--- 2. NUMBA @njit JIT COLD COMPILE TIME ---",
        f"  SA kernel cold compile     : {payload['jit_compile_cold_sec']['sa_kernel']:.3f} s (cached to disk afterwards)",
        f"  4-gram polish cold compile : {payload['jit_compile_cold_sec']['polish_4gram_kernel']:.3f} s (cached to disk afterwards)",
        "",
        "--- 3. SOLVER v3 INNER-LOOP BENCHMARK (S3_naibbe_2025_official B2b, seed = 42) ---",
    ]
    for skey, rec in payload["benchmarks"].items():
        sa = rec["sa_benchmark"]
        pol = rec["polish_4gram_benchmark"]
        cmb = rec["combined_stage2_unit_est"]
        lines.extend([
            f"  [{skey}] V={rec['V_symbols']} symbols (active={rec['n_active_symbols']}), C nnz={rec['nnz_C']} ({rec['C_density_pct']:.1f}% dense):",
            f"    SA ({sa['n_restarts']}x{sa['sa_steps_per_restart']} = {sa['total_steps']:,} steps):",
            f"      Pure NumPy : {sa['numpy_sec']:>7.4f} s ({sa['numpy_steps_per_sec']:>10,.1f} steps/s) | sample_obj={sa['sample_best_score_np']:.6f}",
            f"      Numba @njit: {sa['numba_sec']:>7.4f} s ({sa['numba_steps_per_sec']:>10,.1f} steps/s) | sample_obj={sa['sample_best_score_nb']:.6f}",
            f"      Speedup    : {sa['speedup_x']:>6.2f}x | max|diff| = {sa['max_abs_obj_diff']:.3e} (PASS <1e-9: {sa['parity_pass_lt_1e9']}) | exact_m = {sa['exact_map_match']}",
            f"    4-Gram KN Greedy Polish ({pol['n_runs']} runs x 2 passes, max_syms=180):",
            f"      Pure NumPy : {pol['numpy_sec']:>7.4f} s | sample_bpc={pol['sample_bpc_np']:.6f}",
            f"      Numba @njit: {pol['numba_sec']:>7.4f} s | sample_bpc={pol['sample_bpc_nb']:.6f}",
            f"      Speedup    : {pol['speedup_x']:>6.2f}x | max|diff| = {pol['max_abs_bpc_diff']:.3e} (PASS <1e-9: {pol['parity_pass_lt_1e9']}) | exact_m = {pol['exact_map_match']}",
            f"    Combined (SA + 4-Gram Polish): {cmb['numpy_sa_plus_polish_sec']:.4f}s -> {cmb['numba_sa_plus_polish_sec']:.4f}s ({cmb['combined_speedup_x']:.2f}x faster)",
            "",
        ])
    return "\n".join(lines) + "\n"


def main() -> None:
    payload = run_benchmark()
    txt = format_report_stdout(payload)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "bench_hw_accel.txt"
    json_path = LOGS_DIR / "bench_hw_accel.json"
    log_path.write_text(txt, encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(txt)
    print(f"[Saved raw stdout -> {log_path}]")
    print(f"[Saved JSON summary -> {json_path}]")


if __name__ == "__main__":
    main()
