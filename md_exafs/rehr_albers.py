"""JAX-accelerated Rehr-Albers curved-wave EXAFS scattering engine.

Implements FEFF8.5L's ``genfmt`` (Rehr & Albers, Phys. Rev. B 41, 8139, 1990)
and ``feffdt``/``import`` equations in pure, ``jit``/``vmap``-able JAX so that
thousands of MD snapshot paths can be evaluated in memory on CPU or GPU with
zero temporary files.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .phase_pad import BOHR, PhaseData

# EXAFS phase/amplitude precision requires float64 / complex128
jax.config.update("jax_enable_x64", True)


class _LambdaSpec(NamedTuple):
    mlam: tuple[int, ...]
    nlam: tuple[int, ...]
    lamx: int
    laml0x: int
    mmaxp1: int
    nmax: int


def _setlam_static(nleg: int, ilinit: int, iorder: int = 2) -> _LambdaSpec:
    """Compute static (mu, nu) index lists matching FEFF8.5L ``setlam.f``."""
    nsc = nleg - 1
    if nsc == 1:
        mmax = ilinit
        nmax = ilinit
        iord = 2 * nmax + mmax
    elif 0 <= iorder < 10:
        iord = iorder
        mmax = iord
        nmax = iord // 2
    else:
        raise ValueError(f"Unsupported iorder={iorder}; expected 0 <= iorder < 10")

    mlam0: list[int] = []
    nlam0: list[int] = []
    for n in range(nmax + 1):
        for m in range(mmax + 1):
            if 2 * n + m > iord:
                continue
            mlam0.append(-m)
            nlam0.append(n)
            if m != 0:
                mlam0.append(m)
                nlam0.append(n)

    # Sort so entries with |m| <= ilinit and n <= ilinit come first (minimizes laml0x)
    first_m: list[int] = []
    first_n: list[int] = []
    rest_m: list[int] = []
    rest_n: list[int] = []
    for m, n in zip(mlam0, nlam0, strict=True):
        if n <= ilinit and abs(m) <= ilinit:
            first_m.append(m)
            first_n.append(n)
        else:
            rest_m.append(m)
            rest_n.append(n)

    mlam = tuple(first_m + rest_m)
    nlam = tuple(first_n + rest_n)
    lamx = len(mlam)
    laml0x = len(first_m)
    mmaxp1_out = max(m + 1 for m in mlam)
    nmax_out = max(nlam)
    return _LambdaSpec(mlam, nlam, lamx, laml0x, mmaxp1_out, nmax_out)


def _compute_xnlm(lmaxp1: int, mmaxp1: int) -> np.ndarray:
    """Legendre normalization factors ``sqrt((2l+1)(l-m)!/(l+m)!)`` (``snlm.f``)."""
    afac = 1.0 / 64.0
    flg = np.ones(211, dtype=np.float64)
    for i in range(1, 211):
        flg[i] = flg[i - 1] * i * afac

    xnlm = np.zeros((lmaxp1, mmaxp1), dtype=np.float64)
    for l_val in range(lmaxp1):
        for m in range(min(mmaxp1, l_val + 1)):
            cnlm = (2 * l_val + 1) * flg[l_val - m] / flg[l_val + m]
            xnlm[l_val, m] = np.sqrt(cnlm) * (afac**m)
    return xnlm


def _bcoef_unpolarized(kinit: int, le2: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Compute unpolarized (``ipol=0, ispin=0``) ``lind`` and diagonal ``bmat`` (``bcoef.f``)."""
    lx = 3  # FEFF8.5L dim.h parameter lx
    lind = np.full(8, -1, dtype=np.int32)
    bdiag = np.zeros(8, dtype=np.float64)

    # 3 dipole transitions (k = -1, 0, +1 -> indices 0, 1, 2)
    for k in (-1, 0, 1):
        kap = -kinit if k == 0 else (kinit + k)
        lkap = abs(kap) - 1 if kap <= 0 else kap
        if lkap <= lx:
            lind[k + 1] = lkap
            # Summed over ms = 0, 1: 2 * (-0.5 / (2*l+1) / 3) = -1 / (3 * (2*l+1))
            bdiag[k + 1] = -1.0 / (3.0 * (2 * lkap + 1))

    # 5 quadrupole / M1 transitions (k = -2..2 -> indices 3..7)
    if le2 != 0:
        for k in (-2, -1, 0, 1, 2):
            jkap = max(abs(kinit) + k, 0)
            kap = jkap
            if (kinit < 0 and abs(k) != 1) or (kinit > 0 and abs(k) == 1):
                kap = -jkap
            lkap = -kap - 1 if kap <= 0 else kap
            if lkap <= lx and not (le2 == 1 and abs(k) == 2):
                i2 = 5 if le2 == 2 else 3
                lind[k + 5] = lkap
                bdiag[k + 5] = 1.0 / (i2 * (2 * lkap + 1))

    return lind, bdiag


def _trig_jax(vec: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute ``(ct, st, cp, sp)`` for a 3D vector, matching FEFF's ``trig``."""
    x, y, z = vec[..., 0], vec[..., 1], vec[..., 2]
    r = jnp.sqrt(x * x + y * y + z * z)
    r_safe = jnp.where(r > 1e-30, r, 1.0)
    ct = jnp.where(r > 1e-30, z / r_safe, 1.0)
    rho = jnp.sqrt(x * x + y * y)
    st = jnp.where(r > 1e-30, rho / r_safe, 0.0)
    rho_safe = jnp.where(rho > 1e-30, rho, 1.0)
    cp = jnp.where(rho > 1e-30, x / rho_safe, 1.0)
    sp = jnp.where(rho > 1e-30, y / rho_safe, 0.0)
    return ct, st, cp, sp


def _arg_jax(z: jax.Array, default: jax.Array) -> jax.Array:
    """Complex argument with fallback when ``|z|`` vanishes (FEFF's ``arg``)."""
    mag = jnp.abs(z)
    return jnp.where(mag > 1e-12, jnp.arctan2(jnp.imag(z), jnp.real(z)), default)


def _path_geometry_jax(coords_ang: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute ``(ri, beta, eta)`` in Bohr & radians for a single path ``(nleg, 3)``.

    ``coords_ang[0]`` is the absorbing atom; ``coords_ang[1:]`` are scatterers 1..nsc.
    Matches ``rdpath.f`` for ``ipol = 0``.
    """
    # Reorder to rdpath convention: rat[0]=abs, rat[1..nsc]=scatterers, rat[nleg]=abs
    rat = jnp.concatenate([coords_ang, coords_ang[0:1]], axis=0) / BOHR  # (nleg+1, 3)

    # Leg vectors: leg j (0..nleg-1) goes from rat[j] -> rat[j+1]
    # Note: in rdpath.f (1-based j=1..nleg):
    #   j=1..nsc: i=j, ip1=j+1, im1=j-1 -> incoming = rat[j]-rat[j-1], outgoing = rat[j+1]-rat[j]
    #   j=nleg:   i=0, ip1=1,   im1=nsc -> incoming = rat[nleg]-rat[nsc], outgoing = rat[1]-rat[0]
    v_in = (
        rat[1:] - rat[:-1]
    )  # (nleg, 3): leg 0 = rat[1]-rat[0], ..., leg nleg-1 = rat[nleg]-rat[nsc]
    v_out = jnp.roll(
        v_in, shift=-1, axis=0
    )  # (nleg, 3): outgoing from vertex j+1 (wrapping to abs)

    ri = jnp.linalg.norm(v_in, axis=-1)  # (nleg,)

    ctp, stp, cpp, spp = _trig_jax(v_out)
    ct, st, cp, sp = _trig_jax(v_in)

    cppp = cp * cpp + sp * spp
    sppp = spp * cp - cpp * sp
    phi = jnp.arctan2(sp, cp)
    phip = jnp.arctan2(spp, cpp)

    alph = -(st * ctp - ct * stp * cppp - 1j * stp * sppp)
    cos_beta = jnp.clip(ct * ctp + st * stp * cppp, -1.0, 1.0)
    gamm = -(st * ctp * cppp - ct * stp + 1j * st * sppp)

    alpha_raw = _arg_jax(alph, phip - phi)
    beta = jnp.arccos(cos_beta)
    gamma_raw = _arg_jax(gamm, jnp.zeros_like(phi))

    # Convert frame rotation -> vector rotation (rdpath.f lines 131-133)
    alpha = jnp.pi - gamma_raw
    gamma = jnp.pi - alpha_raw

    # eta[j] = alpha[j-1] + gamma[j] (cyclic)
    eta = jnp.roll(alpha, shift=1, axis=0) + gamma
    return ri, beta, eta


def _rot3i_jax(beta: jax.Array, lmaxp1: int, mmaxp1: int) -> jax.Array:
    """Compute Wigner d-matrices ``d^l_{m1, m2}(beta)`` for ``l=0..lmaxp1-1``, ``|m1|,|m2| < mmaxp1``.

    Exact port of FEFF8.5L ``rot3i.f`` (Edmonds 4.4.1 recursion), unrolled over
    static ``lmaxp1`` for XLA compilation.
    Returns array of shape ``(lmaxp1, 2*mmax+1, 2*mmax+1)`` where index ``m + mmax``
    corresponds to signed ``m in [-mmax, +mmax]``.
    """
    mmax = mmaxp1 - 1
    xc = jnp.cos(0.5 * beta)
    xs = jnp.sin(0.5 * beta)
    s = jnp.sin(beta)
    xc2 = xc * xc
    xs2 = xs * xs

    # dri0 stores (2*l+1, 2*l+1) embedded in (2*lmaxp1-1, 2*lmaxp1-1)
    # Build level by level in Python list of 2D arrays, then extract central (2*mmax+1) window
    out_levels: list[jax.Array] = []

    def _extract_window(mat: jax.Array, l_val: int) -> jax.Array:
        # mat has shape (2*l_val+1, 2*l_val+1) with index m + l_val for m in [-l_val, l_val]
        w = jnp.zeros((2 * mmax + 1, 2 * mmax + 1), dtype=jnp.float64)
        mx = min(l_val, mmax)
        lo_dst = mmax - mx
        hi_dst = mmax + mx + 1
        lo_src = l_val - mx
        hi_src = l_val + mx + 1
        return w.at[lo_dst:hi_dst, lo_dst:hi_dst].set(mat[lo_src:hi_src, lo_src:hi_src])

    # l = 0
    d_prev = jnp.ones((1, 1), dtype=jnp.float64)
    out_levels.append(_extract_window(d_prev, 0))

    if lmaxp1 >= 2:
        s_r2 = s / np.sqrt(2.0)
        cb = jnp.cos(beta)
        d_cur = jnp.array(
            [
                [xc2, s_r2, xs2],
                [-s_r2, cb, s_r2],
                [xs2, -s_r2, xc2],
            ],
            dtype=jnp.float64,
        )
        out_levels.append(_extract_window(d_cur, 1))
        d_prev = d_cur

    # Recursion for l_idx = 3..lmaxp1 (Fortran 1-based l_idx, physical l = l_idx - 1)
    for l_idx in range(3, lmaxp1 + 1):
        l_val = l_idx - 1
        dim = 2 * l_val + 1  # = 2*l_idx - 1
        lm = 2 * l_val - 1  # = 2*l_idx - 3 = d_prev.shape[0]
        # Vectorized over n in 1..dim (0-based ni = 0..dim-1), m in 1..lm (0-based mi = 0..lm-1)
        n_arr = np.arange(1, dim + 1, dtype=np.float64)[:, None]  # (dim, 1)
        m_arr = np.arange(1, lm + 1, dtype=np.float64)[None, :]  # (1, lm)

        t = (2 * l_idx - 1 - m_arr) * (2 * l_idx - 2 - m_arr)
        t1 = np.maximum((2 * l_idx - 1 - n_arr) * (2 * l_idx - 2 - n_arr), 0.0)
        t2 = np.maximum((2 * l_idx - 1 - n_arr) * (n_arr - 1), 0.0)
        t3 = np.maximum((n_arr - 2) * (n_arr - 1), 0.0)

        f1 = jnp.asarray(np.sqrt(t1 / t))
        f2 = jnp.asarray(np.sqrt(t2 / t))
        f3 = jnp.asarray(np.sqrt(t3 / t))

        # Pad d_prev vertically by 2 on top and 2 on bottom so slices n, n-1, n-2 are simple
        # d_prev has rows 0..lm-1 corresponding to Fortran 1..lm
        pad = jnp.zeros((lm + 4, lm), dtype=jnp.float64)
        pad = pad.at[2 : 2 + lm, :].set(d_prev)
        # For ni in 0..dim-1 (Fortran n = ni+1):
        #   d_prev[n]   -> pad[ni + 2]
        #   d_prev[n-1] -> pad[ni + 1]
        #   d_prev[n-2] -> pad[ni]
        block = (
            f1 * xc2 * pad[2 : 2 + dim, :]
            - f2 * s * pad[1 : 1 + dim, :]
            + f3 * xs2 * pad[0:dim, :]
        )

        d_cur = jnp.zeros((dim, dim), dtype=jnp.float64)
        d_cur = d_cur.at[:, :lm].set(block)
        # Symmetry fill for last 2 columns (n > 2*l_idx - 3 -> ni = dim-2, dim-1)
        for ni in (dim - 2, dim - 1):
            n_f = ni + 1
            signs = jnp.asarray(
                [(-1.0) ** (n_f - (mi + 1)) for mi in range(lm)], dtype=jnp.float64
            )
            d_cur = d_cur.at[:lm, ni].set(signs * block[ni, :])
        # Bottom-right 2x2 corner (rot3i.f lines 94-97)
        d_cur = d_cur.at[dim - 2, dim - 2].set(d_cur[1, 1])
        d_cur = d_cur.at[dim - 1, dim - 2].set(-d_cur[0, 1])
        d_cur = d_cur.at[dim - 2, dim - 1].set(-d_cur[1, 0])
        d_cur = d_cur.at[dim - 1, dim - 1].set(d_cur[0, 0])

        out_levels.append(_extract_window(d_cur, l_val))
        d_prev = d_cur

    return jnp.stack(out_levels, axis=0)


def _sclmz_jax(rho: jax.Array, lmaxp1: int, mnmxp1: int) -> jax.Array:
    """Compute spherical wave factors ``clm(z)`` for arbitrary batch shape ``rho``.

    Exact port of FEFF8.5L ``sclmz.f``.
    Returns array of shape ``(*rho.shape, lmaxp1, mnmxp1)``.
    """
    z = -1j / jnp.where(jnp.abs(rho) > 1e-30, rho, 1.0)
    batch_shape = rho.shape
    zeros = jnp.zeros(batch_shape, dtype=jnp.complex128)
    ones = jnp.ones(batch_shape, dtype=jnp.complex128)

    cols: list[list[jax.Array]] = [
        [zeros for _ in range(lmaxp1)] for _ in range(mnmxp1)
    ]

    # m = 0 (im = 1 in Fortran)
    cols[0][0] = ones
    if lmaxp1 >= 2:
        cols[0][1] = ones - z
    for il in range(2, lmaxp1):
        cols[0][il] = cols[0][il - 2] - z * (2 * il - 1) * cols[0][il - 1]

    # m = 1 .. min(mnmxp1, lmaxp1) - 1
    cmm = ones
    mmxp1 = min(mnmxp1, lmaxp1)
    for m in range(1, mmxp1):
        im = m + 1  # Fortran 1-based
        cmm = -cmm * (2 * m - 1) * z
        cols[m][m] = cmm
        if m + 1 < lmaxp1:
            cols[m][m + 1] = cmm * (2 * m + 1) * (1.0 - im * z)
        for il in range(m + 2, lmaxp1):
            l_val = il - 1
            cols[m][il] = cols[m][il - 2] - (2 * l_val + 1) * z * (
                cols[m][il - 1] + cols[m - 1][il - 1]
            )

    # Stack to (*batch_shape, lmaxp1, mnmxp1)
    col_arrays = [jnp.stack(c, axis=-1) for c in cols]  # each (*batch, lmaxp1)
    return jnp.stack(col_arrays, axis=-1)


@lru_cache(maxsize=32)
def _build_nleg_kernel(
    nleg: int,
    lmaxp1: int,
    ltot_max: int,
    ilinit: int,
    kinit: int,
    nsp: int,
    iorder: int = 2,
    le2: int = 0,
) -> Callable[..., tuple[jax.Array, jax.Array]]:
    """Compile a specialized JAX ``vmap``+``jit`` Rehr-Albers kernel for fixed ``nleg``."""
    spec = _setlam_static(nleg, ilinit, iorder=iorder)
    mlam = np.array(spec.mlam, dtype=np.int32)
    nlam = np.array(spec.nlam, dtype=np.int32)
    lamx = spec.lamx
    laml0x = spec.laml0x
    mmaxp1 = spec.mmaxp1
    mmax = mmaxp1 - 1
    mnmxp1 = mmaxp1 + spec.nmax

    xnlm_np = _compute_xnlm(lmaxp1, mmaxp1)

    lind_np, bdiag_np = _bcoef_unpolarized(kinit, le2=le2)
    active_k = [k for k in range(8) if lind_np[k] >= 0]
    active_l = np.array([lind_np[k] for k in active_k], dtype=np.int32)
    active_b = jnp.asarray([bdiag_np[k] for k in active_k], dtype=jnp.float64)
    active_k_idx = jnp.asarray(active_k, dtype=np.int32)

    # Precompute static index arrays for fmtrxi / mmtrxi
    abs_m = np.abs(mlam)  # (lamx,)
    m_plus_n = abs_m + nlam  # (lamx,)
    l_idx = np.arange(lmaxp1, dtype=np.int32)  # (lmaxp1,)

    # cam_mask[l, lam] = xnlm[l, |m|] * (-1)^|m| if (|m| + n <= l) else 0
    cam_np = np.zeros((lmaxp1, lamx), dtype=np.float64)
    camt_inv_xnlm_np = np.zeros((lmaxp1, lamx), dtype=np.float64)
    for lam in range(lamx):
        am = int(abs_m[lam])
        nn = int(nlam[lam])
        for l_val in range(lmaxp1):
            if am + nn <= l_val:
                cam_np[l_val, lam] = xnlm_np[l_val, am] * ((-1.0) ** am)
            if am <= l_val and nn <= l_val:
                camt_inv_xnlm_np[l_val, lam] = 1.0 / xnlm_np[l_val, am]

    cam = jnp.asarray(cam_np)  # (lmaxp1, lamx)
    camt_inv = jnp.asarray(camt_inv_xnlm_np)  # (lmaxp1, lamx)
    m_plus_n_j = jnp.asarray(m_plus_n, dtype=jnp.int32)
    nlam_j = jnp.asarray(nlam, dtype=jnp.int32)
    mlam_f = jnp.asarray(mlam, dtype=jnp.float64)
    m_rot_idx = jnp.asarray(mlam + mmax, dtype=jnp.int32)

    # Central atom l-indices for active dipole/quadrupole channels
    active_l_j = jnp.asarray(active_l, dtype=jnp.int32)
    # Masks for termination matrix: iam <= l
    term_cam_np = np.zeros((len(active_k), laml0x), dtype=np.float64)
    term_camt_np = np.zeros((len(active_k), laml0x), dtype=np.float64)
    for ak, lval in enumerate(active_l):
        for lam in range(laml0x):
            am = int(abs_m[lam])
            nn = int(nlam[lam])
            if am + nn <= lval:
                term_cam_np[ak, lam] = xnlm_np[lval, am] * ((-1.0) ** am)
            if am <= lval and nn <= lval:
                term_camt_np[ak, lam] = (2 * lval + 1) / xnlm_np[lval, am]
    term_cam = jnp.asarray(term_cam_np)  # (n_ak, laml0x)
    term_camt = jnp.asarray(term_camt_np)  # (n_ak, laml0x)

    # Precompute constant d^l_{m1, m2}(pi) = (-1)^(l + m1) * delta_{m1, -m2} for nleg == 2 fast path
    d_pi_np = np.zeros((lmaxp1, 2 * mmax + 1, 2 * mmax + 1), dtype=np.float64)
    for l_val in range(lmaxp1):
        for m1 in range(-mmax, mmax + 1):
            m2 = -m1
            if abs(m1) <= l_val:
                d_pi_np[l_val, m1 + mmax, m2 + mmax] = (-1.0) ** (l_val + m1)
    d_pi = jnp.asarray(d_pi_np)

    # l_range for t-matrix j-average
    l_f = jnp.asarray(l_idx, dtype=jnp.float64)  # (lmaxp1,)

    def _single_path(
        coords_ang: jax.Array,  # (nleg, 3)
        ipots: jax.Array,  # (nleg,) int32, ipots[0] = absorber (0)
        em: jax.Array,  # (ne1,) complex128
        eref: jax.Array,  # (nsp, ne1) complex128
        xk: jax.Array,  # (ne1,) float64
        ph: jax.Array,  # (nsp, nph+1, ne1, 2*ltot_max+1) complex128
        rkk: jax.Array,  # (nsp, 8, ne1) complex128
        lmax_arr: jax.Array,  # (ne1, nph+1) int32
    ) -> tuple[jax.Array, jax.Array]:
        if nleg == 2:
            r_bohr = jnp.linalg.norm(coords_ang[1] - coords_ang[0]) / BOHR
            ri = jnp.array([r_bohr, r_bohr], dtype=jnp.float64)
            reff = r_bohr
            eta = jnp.zeros(2, dtype=jnp.float64)
            dri = jnp.stack([d_pi, d_pi], axis=0)
        else:
            ri, beta, eta = _path_geometry_jax(coords_ang)
            reff = 0.5 * jnp.sum(ri)
            # Wigner d-matrices for all nleg vertices: shape (nleg, lmaxp1, 2*mmax+1, 2*mmax+1)
            dri = jax.vmap(lambda b: _rot3i_jax(b, lmaxp1, mmaxp1))(beta)

        # Scatterer ipots in rdpath order: ipot_sc[0..nsc-1] = ipots[1..nleg-1]
        ipot_sc = ipots[1:]  # (nsc,)

        cchi_total = jnp.zeros(em.shape, dtype=jnp.complex128)

        for isp in range(nsp):
            ck = jnp.sqrt(2.0 * (em - eref[isp]))  # (ne1,)
            valid_ck = jnp.abs(ck) > 1e-16
            if nleg == 2:
                rho_1 = ck * ri[0]  # (ne1,)
                rho = jnp.stack([rho_1, rho_1], axis=-1)  # (ne1, 2)
                clm_1 = _sclmz_jax(rho_1, lmaxp1, mnmxp1)  # (ne1, lmaxp1, mnmxp1)
                clmi = jnp.stack([clm_1, clm_1], axis=1)  # (ne1, 2, lmaxp1, mnmxp1)
            else:
                # rho: (ne1, nleg)
                rho = ck[:, None] * ri[None, :]
                # clmi: (ne1, nleg, lmaxp1, mnmxp1)
                clmi = _sclmz_jax(rho, lmaxp1, mnmxp1)

            # Build scattering matrices f_sc[s] for s = 0..nsc-1 (1-based ilegp = s+1, ileg = s+2)
            def _make_fmat(
                s_idx: int,
                n_row: int,
                n_col: int,
                _isp: int = isp,
                _clmi: jax.Array = clmi,
            ) -> jax.Array:
                ilegp = s_idx
                ileg = (s_idx + 1) % nleg
                iph = ipot_sc[s_idx]

                # j-averaged t-matrix: (ne1, lmaxp1)
                ph_e = ph[_isp, iph]  # (ne1, 2*ltot_max+1)
                ph_neg = ph_e[:, ltot_max - l_idx]  # (ne1, lmaxp1)
                ph_pos = ph_e[:, ltot_max + l_idx]  # (ne1, lmaxp1)
                tl = (jnp.exp(2j * ph_neg) - 1.0) / 2j
                tr = (jnp.exp(2j * ph_pos) - 1.0) / 2j
                tltl = tl * (l_f[None, :] + 1.0) + tr * l_f[None, :]  # (ne1, lmaxp1)

                # Mask l > lmax(ie, iph)
                l_mask = (l_idx[None, :] <= lmax_arr[:, iph][:, None]).astype(
                    jnp.float64
                )
                tltl = tltl * l_mask

                # gam: (ne1, lmaxp1, n_row)
                clm_out = _clmi[:, ileg, :, :]  # (ne1, lmaxp1, mnmxp1)
                clm_in = _clmi[:, ilegp, :, :]  # (ne1, lmaxp1, mnmxp1)
                gam = cam[None, :, :n_row] * clm_out[:, :, m_plus_n_j[:n_row]]
                gamtl = (tltl[:, :, None] * camt_inv[None, :, :n_col]) * clm_in[
                    :, :, nlam_j[:n_col]
                ]

                # dri_s: (lmaxp1, n_row, n_col)
                dri_s = dri[ilegp][:, m_rot_idx[:n_row], :][:, :, m_rot_idx[:n_col]]

                # Contract over l: (ne1, n_row, n_col)
                fmat = jnp.einsum("eli,elj,lij->eij", gam, gamtl, dri_s)

                # Phase factor exp(-i * eta[ileg] * m1)
                phase_eta = jnp.exp(-1j * eta[ileg] * mlam_f[:n_row])
                return fmat * phase_eta[None, :, None]

            # Chain product pmat = f(nleg, nleg-1) @ ... @ f(2, 1)
            nsc = nleg - 1
            if nsc == 1:
                pmat = _make_fmat(0, lamx, laml0x)  # (ne1, laml0x, laml0x)
            else:
                pmat = _make_fmat(0, lamx, laml0x)  # (ne1, lamx, laml0x)
                for s in range(1, nsc - 1):
                    f_mid = _make_fmat(s, lamx, lamx)
                    pmat = jnp.matmul(f_mid, pmat)
                f_last = _make_fmat(nsc - 1, laml0x, lamx)
                pmat = jnp.matmul(f_last, pmat)  # (ne1, laml0x, laml0x)

            # Termination matrix mmtrxi: ileg = 0 (leg 1), ilegp = nleg-1 (last leg)
            clm_leg1 = clmi[:, 0, :, :]  # (ne1, lmaxp1, mnmxp1)
            clm_legN = clmi[:, nleg - 1, :, :]  # (ne1, lmaxp1, mnmxp1)

            # For each active dipole/quadrupole channel ak (with l = active_l[ak]):
            # gam_term[e, ak, lam1] = term_cam[ak, lam1] * clm_leg1[e, l, |m1|+n1]
            gam_t = (
                term_cam[None, :, :]
                * clm_leg1[:, active_l_j[:, None], m_plus_n_j[None, :laml0x]]
            )
            gamtl_t = (
                term_camt[None, :, :]
                * clm_legN[:, active_l_j[:, None], nlam_j[None, :laml0x]]
            )

            # bmati_k[ak, lam1, lam2] = bdiag[ak] * dri[nleg-1, l, m1, m2]
            dri_term = dri[nleg - 1][active_l_j, :, :][:, m_rot_idx[:laml0x], :][
                :, :, m_rot_idx[:laml0x]
            ]  # (n_ak, laml0x, laml0x)
            rkk_sq = (rkk[isp, active_k_idx, :] ** 2).T  # (ne1, n_ak)
            w_ek = rkk_sq * active_b[None, :]  # (ne1, n_ak)

            f_term = jnp.einsum("ek,eki,ekj,kij->eij", w_ek, gam_t, gamtl_t, dri_term)
            f_term = f_term * jnp.exp(-1j * eta[0] * mlam_f[:laml0x])[None, :, None]

            # Trace(f_term @ pmat)
            ptrac = jnp.einsum("eij,eji->e", f_term, pmat)

            srho = jnp.sum(rho, axis=-1)
            prho = jnp.prod(rho, axis=-1)
            prho_safe = jnp.where(jnp.abs(prho) > 1e-30, prho, 1.0)
            cfac = jnp.exp(1j * (srho - 2.0 * xk * reff)) / prho_safe
            if nsp == 2 and isp == 0:
                cfac = -cfac

            cchi_isp = jnp.where(valid_ck, ptrac * cfac, 0.0 + 0.0j)
            cchi_total = cchi_total + cchi_isp

        return cchi_total, reff

    return jax.jit(
        jax.vmap(_single_path, in_axes=(0, 0, None, None, None, None, None, None))
    )


class FeffDataBatch(NamedTuple):
    """Batched FEFF scattering factors matching ``feffNNNN.dat`` columns."""

    r_eff_ang: np.ndarray  # (n_paths,) Å
    cchi: np.ndarray  # (n_paths, ne1) complex128 (without 2kr)
    mag_feff: np.ndarray  # (n_paths, ne1) float64, Å
    pha_feff: np.ndarray  # (n_paths, ne1) float64, rad
    cw_ratio: np.ndarray  # (n_paths,) float64, percent relative to reference xportx
    xport: np.ndarray  # (n_paths,) float64, raw importance integral (per deg=1)


def _unwrap_pijump_2d(pha: np.ndarray) -> np.ndarray:
    """Apply FEFF's ``pijump`` 2*pi unwrapping along axis=-1."""
    return np.unwrap(pha.astype(np.float64, copy=False), axis=-1)


def _next_bucket(n: int) -> int:
    """Round batch size up to a fixed bucket (<= 512) to bound RAM and avoid XLA recompiles."""
    if n <= 64:
        return 64
    if n <= 128:
        return 128
    if n <= 256:
        return 256
    return 512


def compute_paths_genfmt(
    phase: PhaseData,
    coords_ang: np.ndarray,
    ipots: np.ndarray,
    degeneracies: np.ndarray | None = None,
    *,
    iorder: int = 2,
    le2: int = 0,
    xportx: float | None = None,
    max_batch: int = 512,
) -> FeffDataBatch:
    """Compute curved-wave FEFF scattering factors for a batch of paths of equal ``nleg``.

    Large path arrays are automatically sliced into bounded sub-batches of at
    most ``max_batch`` paths (default 512) so peak memory stays small (~150-400 MB)
    on both CPU and GPU while reusing a single XLA-compiled kernel.
    """
    coords_arr = np.asarray(coords_ang, dtype=np.float64)
    ipots_arr = np.asarray(ipots, dtype=np.int32)
    if coords_arr.ndim != 3 or coords_arr.shape[2] != 3:
        raise ValueError(
            f"coords_ang must have shape (n_paths, nleg, 3), got {coords_arr.shape}"
        )
    n_paths, nleg, _ = coords_arr.shape
    if ipots_arr.shape != (n_paths, nleg):
        raise ValueError(
            f"ipots must have shape {(n_paths, nleg)}, got {ipots_arr.shape}"
        )

    ne1 = phase.ne1
    if n_paths == 0:
        return FeffDataBatch(
            r_eff_ang=np.empty(0, dtype=np.float64),
            cchi=np.empty((0, ne1), dtype=np.complex128),
            mag_feff=np.empty((0, ne1), dtype=np.float64),
            pha_feff=np.empty((0, ne1), dtype=np.float64),
            cw_ratio=np.empty(0, dtype=np.float64),
            xport=np.empty(0, dtype=np.float64),
        )

    kernel = _build_nleg_kernel(
        nleg=nleg,
        lmaxp1=phase.lmaxp1,
        ltot_max=phase.ltot_max,
        ilinit=phase.ilinit,
        kinit=phase.kinit,
        nsp=phase.nsp,
        iorder=iorder,
        le2=le2,
    )

    em_j = jnp.asarray(phase.em[:ne1])
    eref_j = jnp.asarray(phase.eref[:, :ne1])
    xk_j = jnp.asarray(phase.xk[:ne1])
    ph_j = jnp.asarray(phase.ph[:, :, :ne1, :])
    rkk_j = jnp.asarray(phase.rkk[:, :, :ne1])
    lmax_j = jnp.asarray(phase.lmax[:ne1, :])

    # Process in bounded sub-batches (<= max_batch) to keep peak RAM tiny & reuse 1 XLA kernel
    step = max(64, min(int(max_batch), 512))
    cchi_parts: list[np.ndarray] = []
    reff_parts: list[np.ndarray] = []

    for start in range(0, n_paths, step):
        c_sl = coords_arr[start : start + step]
        ip_sl = ipots_arr[start : start + step]
        m = c_sl.shape[0]
        bucket = _next_bucket(m)
        if bucket > m:
            pad_n = bucket - m
            c_in = np.concatenate([c_sl, np.repeat(c_sl[:1], pad_n, axis=0)], axis=0)
            ip_in = np.concatenate([ip_sl, np.repeat(ip_sl[:1], pad_n, axis=0)], axis=0)
        else:
            c_in = c_sl
            ip_in = ip_sl

        cchi_j, reff_bohr_j = kernel(
            jnp.asarray(c_in),
            jnp.asarray(ip_in),
            em_j,
            eref_j,
            xk_j,
            ph_j,
            rkk_j,
            lmax_j,
        )
        cchi_parts.append(np.asarray(cchi_j[:m]))
        reff_parts.append(np.asarray(reff_bohr_j[:m]))

    cchi = np.concatenate(cchi_parts, axis=0)  # (n_paths, ne1)
    reff_bohr = np.concatenate(reff_parts, axis=0)  # (n_paths,)

    # Convert cchi -> mag_feff, pha_feff matching feffdt.f
    xk = phase.xk[:ne1]
    ck = phase.ck[:ne1]
    im_ck = np.imag(ck)
    xlam = np.where(
        np.abs(im_ck) > 1e-16, 1.0 / np.where(np.abs(im_ck) > 1e-16, im_ck, 1.0), 1e10
    )
    red_fact = phase.red_fact[:ne1]
    real_2phc = phase.real_2phc[:ne1]

    # cfms = cchi * xk * reff^2 * exp(2 * reff / xlam) / redfac
    cfms = (
        cchi
        * xk[None, :]
        * (reff_bohr[:, None] ** 2)
        * np.exp(2.0 * reff_bohr[:, None] / xlam[None, :])
        / red_fact[None, :]
    )
    mag_feff = np.abs(cfms) * BOHR

    eps = 1e-16
    phff = np.where(np.abs(cchi) >= eps, np.arctan2(np.imag(cchi), np.real(cchi)), 0.0)
    phff = _unwrap_pijump_2d(phff)
    pha_feff = phff - real_2phc[None, :]

    # Importance factor matching import.f: deg * trap(|cchi|, |ck|) from ik0..ne1
    ckmag = np.abs(ck)
    ik0_0 = phase.ik0 - 1
    xport_unit = np.trapezoid(np.abs(cchi[:, ik0_0:]), ckmag[ik0_0:], axis=-1)
    deg = (
        np.ones(n_paths, dtype=np.float64)
        if degeneracies is None
        else np.asarray(degeneracies, dtype=np.float64)
    )
    xport_deg = np.abs(deg * xport_unit)
    ref = float(xport_deg[0]) if xportx is None else float(xportx)
    cw_ratio = (
        100.0 * xport_deg / ref if ref > 0.0 else np.zeros(n_paths, dtype=np.float64)
    )

    return FeffDataBatch(
        r_eff_ang=reff_bohr * BOHR,
        cchi=cchi,
        mag_feff=mag_feff,
        pha_feff=pha_feff,
        cw_ratio=cw_ratio,
        xport=xport_unit,
    )


@lru_cache(maxsize=16)
def _spline_interp_matrix_cached(
    k_native_bytes: bytes,
    n_in: int,
    q_bytes: bytes,
    n_out: int,
) -> np.ndarray:
    """Cached builder for exact linear operator ``S`` such that ``S @ y == UnivariateSpline(k_native, y, s=0)(q)``."""
    from scipy.interpolate import UnivariateSpline

    k_native = np.frombuffer(k_native_bytes, dtype=np.float64, count=n_in)
    q = np.frombuffer(q_bytes, dtype=np.float64, count=n_out)
    if n_in < 4:
        basis = np.eye(n_in, dtype=np.float64)
        return np.column_stack(
            [np.interp(q, k_native, basis[:, j]) for j in range(n_in)]
        )
    S = np.empty((n_out, n_in), dtype=np.float64)
    eye = np.eye(n_in, dtype=np.float64)
    for j in range(n_in):
        S[:, j] = UnivariateSpline(k_native, eye[:, j], s=0)(q)
    return S


def _spline_interp_matrix(k_native: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Build exact linear operator ``S`` such that ``S @ y == UnivariateSpline(k_native, y, s=0)(q)``."""
    k_c = np.ascontiguousarray(k_native, dtype=np.float64)
    q_c = np.ascontiguousarray(q, dtype=np.float64)
    return _spline_interp_matrix_cached(
        k_c.tobytes(), len(k_c), q_c.tobytes(), len(q_c)
    )


def evaluate_paths_chi(
    phase: PhaseData,
    batch: FeffDataBatch,
    degeneracies: np.ndarray,
    k_out: np.ndarray,
    *,
    s02: float = 1.0,
    sigma2: float = 0.0,
    e0_shift: float = 0.0,
    deltar: float = 0.0,
) -> np.ndarray:
    """Vectorized evaluation of ``chi(k)`` for a batch of paths on ``k_out``.

    Matches :func:`md_exafs.paths.path_chi` to machine precision while replacing
    per-path SciPy spline fits with a single matrix multiply.

    Returns:
        Array of shape ``(n_paths, len(k_out))`` with each path's ``chi(k)``.
    """
    from .constants import ETOK

    k_out = np.asarray(k_out, dtype=np.float64)
    ne1 = phase.ne1
    k_native = phase.k_ang[:ne1]

    energy = k_out**2 - float(e0_shift) * ETOK
    q = np.sign(energy) * np.sqrt(np.abs(energy))

    S = _spline_interp_matrix(k_native, q)  # (n_k, ne1)

    # Path-independent interpolated quantities: (n_k,)
    rep = S @ phase.rep_ang[:ne1]
    lam = S @ phase.lam_ang[:ne1]
    p_sq = (rep + 1j / lam) ** 2
    p = np.sqrt(p_sq)

    # Path-dependent interpolated quantities: (n_paths, n_k)
    amp_native = batch.mag_feff * phase.red_fact[:ne1][None, :]
    pha_native = batch.pha_feff + phase.real_2phc[:ne1][None, :]
    amp = amp_native @ S.T
    pha = pha_native @ S.T

    reff = batch.r_eff_ang[:, None]  # (n_paths, 1)
    deg = np.asarray(degeneracies, dtype=np.float64)[:, None]

    cchi = np.exp(
        -2.0 * reff * p.imag[None, :]
        - 2.0 * p_sq[None, :] * float(sigma2)
        + 1j
        * (
            2.0 * q[None, :] * reff
            + pha
            + 2.0 * p[None, :] * (float(deltar) - 2.0 * float(sigma2) / reff)
        )
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        cchi = (
            deg * float(s02) * amp * cchi / (q[None, :] * (reff + float(deltar)) ** 2)
        )

    chi = np.asarray(cchi.imag, dtype=np.float64)
    chi[~np.isfinite(chi)] = 0.0
    if chi.shape[1] >= 3 and k_out[0] == 0.0:
        chi[:, 0] = 2.0 * chi[:, 1] - chi[:, 2]
    return chi
