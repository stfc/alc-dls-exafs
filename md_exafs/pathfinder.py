"""In-memory EXAFS scattering pathfinder for ASE structures.

Enumerates single-scattering (2-leg) and multiple-scattering (3+ leg) closed
paths around an absorbing atom directly from an ASE ``Atoms`` object (with
periodic boundary conditions), merges time-reversal and geometrically
degenerate paths, and applies a physics-based plane-wave amplitude filter
(matching FEFF8.5L's ``pathfinder`` criteria) using the precomputed phase
shifts in :class:`~md_exafs.phase_pad.PhaseData`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.neighborlist import primitive_neighbor_list

from .phase_pad import BOHR, PhaseData


@dataclass
class EnumeratedPathGroup:
    """Batch of enumerated paths sharing the same ``nleg``."""

    nleg: int
    coords: np.ndarray  # (n_paths, nleg, 3) Å, coords[:, 0] == (0, 0, 0) absorber
    ipots: np.ndarray  # (n_paths, nleg) int32, ipots[:, 0] == 0
    degeneracies: np.ndarray  # (n_paths,) float64
    r_effs: np.ndarray  # (n_paths,) float64, Å
    leg_elements: list[tuple[str, ...]]  # len n_paths, each len nleg


def _build_z_to_ipot(
    phase: PhaseData, ipot_map: dict[int, int] | None = None
) -> dict[int, int]:
    """Map atomic number Z -> scatterer ipot (1..nph) from PhaseData."""
    if ipot_map is not None:
        return dict(ipot_map)
    mapping: dict[int, int] = {}
    for iph in range(1, phase.nph + 1):
        z = int(phase.iz[iph])
        if z not in mapping:
            mapping[z] = iph
    return mapping


def _extract_cluster(
    structure: Atoms,
    absorber_idx: int,
    radius: float,
    z_to_ipot: dict[int, int],
    *,
    exclude_hydrogen: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Extract Cartesian cluster centered at ``absorber_idx`` within ``radius`` Å.

    Returns ``(coords, ipots, symbols)`` with index 0 being the absorbing atom at (0, 0, 0).
    """
    symbols_all = structure.get_chemical_symbols()
    numbers_all = structure.get_atomic_numbers()
    abs_sym = symbols_all[absorber_idx]

    # Use primitive_neighbor_list for exact PBC handling (works for non-periodic too)
    i_idx, j_idx, d_vecs = primitive_neighbor_list(
        "ijD",
        pbc=structure.pbc,
        cell=structure.cell,
        positions=structure.positions,
        cutoff=float(radius),
        self_interaction=False,
    )
    mask = i_idx == absorber_idx
    nbr_j = j_idx[mask]
    nbr_d = d_vecs[mask]

    coords_list: list[np.ndarray] = [np.zeros(3, dtype=np.float64)]
    ipots_list: list[int] = [0]
    syms_list: list[str] = [abs_sym]

    # Sort neighbors by distance for deterministic ordering
    dists = np.linalg.norm(nbr_d, axis=1)
    order = np.argsort(dists)
    for k in order:
        j = int(nbr_j[k])
        z = int(numbers_all[j])
        if exclude_hydrogen and z == 1:
            continue
        if z not in z_to_ipot:
            known = sorted(z_to_ipot.keys())
            raise ValueError(
                f"Scatterer Z={z} ({symbols_all[j]}) not in PhaseData iz={known}"
            )
        coords_list.append(nbr_d[k].astype(np.float64))
        ipots_list.append(z_to_ipot[z])
        syms_list.append(symbols_all[j])

    return (
        np.asarray(coords_list, dtype=np.float64),
        np.asarray(ipots_list, dtype=np.int32),
        syms_list,
    )


def _precompute_pw_amplitudes(
    phase: PhaseData, k_ref_ang: float = 4.0, n_theta: int = 181
) -> tuple[np.ndarray, float]:
    """Precompute plane-wave ``|f(theta)|`` lookup table per ``ipot`` at ``k_ref_ang``.

    Evaluates ``f(theta) = (1/k) * sum_l (2l+1) * exp(i*delta_l) * sin(delta_l) * P_l(cos(theta))``
    using the j-averaged phase shifts from ``PhaseData``. Used for fast MS pruning.
    """
    from numpy.polynomial.legendre import legval

    ne1 = phase.ne1
    ie = int(np.argmin(np.abs(phase.k_ang[:ne1] - k_ref_ang)))
    k_bohr = max(float(phase.xk[ie]), 0.5)
    lam_bohr = float(phase.lam_ang[ie]) / BOHR

    cos_th = np.linspace(-1.0, 1.0, n_theta)
    f_table = np.zeros((phase.nph + 1, n_theta), dtype=np.float64)
    ltot = phase.ltot_max

    for iph in range(phase.nph + 1):
        lmax = int(phase.lmax[ie, iph])
        coeffs = np.zeros(lmax + 1, dtype=np.complex128)
        for l_val in range(lmax + 1):
            ph_neg = phase.ph[0, iph, ie, ltot - l_val]
            ph_pos = phase.ph[0, iph, ie, ltot + l_val]
            tl = (np.exp(2j * ph_neg) - 1.0) / 2j
            tr = (np.exp(2j * ph_pos) - 1.0) / 2j
            t_avg = (tl * (l_val + 1) + tr * l_val) / (2 * l_val + 1)
            coeffs[l_val] = (2 * l_val + 1) * t_avg / k_bohr
        f_vals = legval(cos_th, coeffs)
        f_table[iph] = np.abs(f_vals) * BOHR  # Å

    return f_table, lam_bohr * BOHR  # (nph+1, n_theta) in Å, lambda in Å


def _pw_lookup(f_table: np.ndarray, iph: int, cos_beta: float) -> float:
    """Fast linear lookup of ``|f(beta)|`` from ``f_table``."""
    n = f_table.shape[1] - 1
    pos = (max(-1.0, min(1.0, cos_beta)) + 1.0) * 0.5 * n
    idx = int(pos)
    if idx >= n:
        return float(f_table[iph, n])
    frac = pos - idx
    return float(f_table[iph, idx] * (1.0 - frac) + f_table[iph, idx + 1] * frac)


def _merge_key(
    ipots: tuple[int, ...],
    rlegs: tuple[float, ...],
    betas: tuple[float, ...],
    r_tol: float = 1e-3,
    b_tol: float = 1e-2,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Canonical degeneracy key invariant under path time reversal."""
    r_q = tuple(int(round(r / r_tol)) for r in rlegs)
    b_q = tuple(int(round(b / b_tol)) for b in betas)
    fwd = (ipots, r_q, b_q)

    # Time-reversed path: scatterers reversed, leg lengths reversed, scatterer betas reversed
    # ipots = (0, i1, i2, ..., im) -> rev = (0, im, ..., i2, i1)
    rev_ipots = (ipots[0],) + ipots[1:][::-1]
    rev_r = r_q[::-1]
    # betas = (beta_sc1, ..., beta_scm, beta_abs) -> rev = (beta_scm, ..., beta_sc1, beta_abs)
    rev_b = b_q[:-1][::-1] + (b_q[-1],)
    rev = (rev_ipots, rev_r, rev_b)
    return fwd if fwd <= rev else rev


def enumerate_paths(
    structure: Atoms,
    absorber_idx: int,
    phase: PhaseData,
    *,
    radius: float = 4.0,
    max_nleg: int = 4,
    pw_crit: float = 2.5,
    exclude_hydrogen: bool = False,
    ipot_map: dict[int, int] | None = None,
    merge_degeneracies: bool = True,
) -> list[EnumeratedPathGroup]:
    """Enumerate SS and MS scattering paths around ``absorber_idx``.

    Args:
        structure: ASE ``Atoms`` structure (periodic or molecular).
        absorber_idx: 0-based index of the absorbing atom in ``structure``.
        phase: Parsed :class:`PhaseData` from ``phase.pad``.
        radius: Maximum effective half-path length ``R_max`` in Ångström.
        max_nleg: Maximum number of legs (2 = SS only, 3 = SS+3-leg, 4 = up to 4-leg).
        pw_crit: Plane-wave amplitude cutoff (% of strongest SS path) for pruning
            weak multiple-scattering paths (default 2.5%, matching FEFF8.5L).
            Set to 0.0 to disable plane-wave pruning.
        exclude_hydrogen: Exclude H atoms from the cluster (matching ``FeffConfig``).
        ipot_map: Optional override mapping atomic number Z -> FEFF ``ipot``.
        merge_degeneracies: Merge geometrically equivalent paths into degeneracy weights.

    Returns:
        List of :class:`EnumeratedPathGroup` objects, one per ``nleg`` that has paths.
    """
    z_to_ipot = _build_z_to_ipot(phase, ipot_map)
    coords, ipots, syms = _extract_cluster(
        structure,
        absorber_idx,
        radius=radius,
        z_to_ipot=z_to_ipot,
        exclude_hydrogen=exclude_hydrogen,
    )
    n_atoms = len(coords)
    if n_atoms <= 1:
        return []

    # Pairwise displacement vectors & distances
    diff = coords[None, :, :] - coords[:, None, :]  # diff[a, b] = coords[b] - coords[a]
    dist = np.linalg.norm(diff, axis=-1)
    # Unit direction vectors u[a, b] = (coords[b] - coords[a]) / dist[a, b]
    with np.errstate(divide="ignore", invalid="ignore"):
        uvec = np.where(
            dist[:, :, None] > 1e-12, diff / np.maximum(dist[:, :, None], 1e-12), 0.0
        )

    max_total_len = 2.0 * float(radius) + 1e-6

    # Plane-wave amplitude lookup for MS pruning
    use_pw = pw_crit > 0.0 and max_nleg >= 3
    if use_pw:
        f_table, lam_ref = _precompute_pw_amplitudes(phase)
        # Reference amplitude from strongest 2-leg SS path (beta = pi -> cos_beta = -1)
        ss_amps = [
            _pw_lookup(f_table, int(ipots[i]), -1.0)
            * np.exp(-2.0 * dist[0, i] / lam_ref)
            / (dist[0, i] ** 2)
            for i in range(1, n_atoms)
            if dist[0, i] <= radius + 1e-6
        ]
        ref_pw_amp = max(ss_amps) if ss_amps else 1.0
        pw_thresh = (pw_crit / 100.0) * ref_pw_amp
    else:
        f_table = np.empty((0, 0))
        lam_ref = 10.0
        pw_thresh = 0.0

    # Collect raw paths per nleg: list of (atom_indices_tuple, deg, r_eff, rlegs, betas)
    raw_by_nleg: dict[
        int,
        list[
            tuple[tuple[int, ...], float, float, tuple[float, ...], tuple[float, ...]]
        ],
    ] = {nl: [] for nl in range(2, max_nleg + 1)}

    # --- 2-leg SS paths ---
    for i in range(1, n_atoms):
        r = float(dist[0, i])
        if r <= radius + 1e-6:
            raw_by_nleg[2].append(((0, i), 1.0, r, (r, r), (np.pi, np.pi)))

    # --- 3-leg to max_nleg MS paths via bounded DFS ---
    if max_nleg >= 3:
        # Adjacency list of atoms within max_total_len (skip self)
        min_r_from_origin = float(np.min(dist[0, 1:]))

        def _dfs(
            path: list[int],
            cur_len: float,
            pw_prod: float,
        ) -> None:
            depth = len(path)  # current number of vertices (absorber is path[0] == 0)
            last = path[-1]
            prev = path[-2]

            # If we can close this path back to 0 (valid when depth >= 3 and last != 0):
            if depth >= 3 and last != 0:
                r_back = float(dist[last, 0])
                tot_len = cur_len + r_back
                if tot_len <= max_total_len:
                    # Time-reversal canonicalization: keep path[1:] <= reversed(path[1:])
                    sc_seq = path[1:]
                    sc_rev = sc_seq[::-1]
                    if sc_seq <= sc_rev:
                        deg = 1.0 if sc_seq == sc_rev else 2.0
                        # Compute exact betas & rlegs + final PW amplitude check
                        nleg = depth
                        # Last scatterer angle at `last` between (prev->last) and (last->0)
                        cos_b_last = float(np.dot(uvec[prev, last], uvec[last, 0]))
                        keep = True
                        if use_pw:
                            f_last = _pw_lookup(f_table, int(ipots[last]), cos_b_last)
                            amp = (
                                pw_prod * f_last * np.exp(-tot_len / lam_ref) / (r_back)
                            )
                            # Multiply by 1/r_01 already in pw_prod; compare against ref_pw_amp
                            # Note: deg * amp for symmetric paths
                            if deg * amp < pw_thresh:
                                keep = False
                        if keep:
                            rlegs_l: list[float] = []
                            betas_l: list[float] = []
                            for k in range(nleg):
                                a = path[k]
                                b = path[(k + 1) % nleg]
                                c = path[(k + 2) % nleg]
                                rlegs_l.append(float(dist[a, b]))
                                cb = float(
                                    np.clip(np.dot(uvec[a, b], uvec[b, c]), -1.0, 1.0)
                                )
                                betas_l.append(float(np.arccos(cb)))
                            raw_by_nleg[nleg].append(
                                (
                                    tuple(path),
                                    deg,
                                    0.5 * tot_len,
                                    tuple(rlegs_l),
                                    tuple(betas_l),
                                )
                            )

            # Expand if we can add another vertex (depth < max_nleg)
            if depth >= max_nleg:
                return

            rem_budget = max_total_len - cur_len
            # Allow visiting 0 as an intermediate bounce only if depth < max_nleg - 1
            start_v = 0 if (last != 0 and depth < max_nleg - 1) else 1
            for nxt in range(start_v, n_atoms):
                if nxt == last:
                    continue
                r_step = float(dist[last, nxt])
                if r_step < 1e-6:
                    continue
                # Lower bound on remaining length to close back to 0:
                min_close = float(dist[nxt, 0]) if nxt != 0 else min_r_from_origin
                if r_step + min_close > rem_budget:
                    continue

                if use_pw:
                    cos_b = float(np.dot(uvec[prev, last], uvec[last, nxt]))
                    f_val = _pw_lookup(f_table, int(ipots[last]), cos_b)
                    next_pw = pw_prod * f_val / r_step
                    # Upper-bound prune: even with generous forward scattering (~1.5 Å)
                    # on remaining legs, if already way below threshold, skip
                    if (
                        next_pw
                        * np.exp(-(cur_len + r_step + min_close) / lam_ref)
                        / max(min_close, 1.0)
                        < pw_thresh * 0.05
                    ):
                        continue
                else:
                    next_pw = pw_prod

                path.append(nxt)
                _dfs(path, cur_len + r_step, next_pw)
                path.pop()

        for i in range(1, n_atoms):
            r0i = float(dist[0, i])
            if r0i + min_r_from_origin > max_total_len:
                continue
            _dfs([0, i], r0i, 1.0 / r0i)

    # Merge degeneracies and pack into contiguous arrays per nleg
    groups: list[EnumeratedPathGroup] = []
    for nleg in range(2, max_nleg + 1):
        entries = raw_by_nleg[nleg]
        if not entries:
            continue

        if merge_degeneracies:
            merged: dict[
                tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
                tuple[tuple[int, ...], float, float],
            ] = {}
            for atom_seq, deg, r_eff, rlegs, betas in entries:
                ip_seq = tuple(int(ipots[idx]) for idx in atom_seq)
                key = _merge_key(ip_seq, rlegs, betas)
                if key in merged:
                    prev_seq, prev_deg, prev_reff = merged[key]
                    merged[key] = (prev_seq, prev_deg + deg, prev_reff)
                else:
                    merged[key] = (atom_seq, deg, r_eff)
            final_list = sorted(merged.values(), key=lambda x: x[2])
        else:
            final_list = sorted(
                [(seq, deg, r_eff) for seq, deg, r_eff, _, _ in entries],
                key=lambda x: x[2],
            )

        n_p = len(final_list)
        c_arr = np.empty((n_p, nleg, 3), dtype=np.float64)
        ip_arr = np.empty((n_p, nleg), dtype=np.int32)
        deg_arr = np.empty(n_p, dtype=np.float64)
        reff_arr = np.empty(n_p, dtype=np.float64)
        elem_list: list[tuple[str, ...]] = []

        for idx, (atom_seq, deg, r_eff) in enumerate(final_list):
            c_arr[idx] = coords[list(atom_seq)]
            ip_arr[idx] = ipots[list(atom_seq)]
            deg_arr[idx] = deg
            reff_arr[idx] = r_eff
            elem_list.append(tuple(syms[a] for a in atom_seq))

        groups.append(
            EnumeratedPathGroup(
                nleg=nleg,
                coords=c_arr,
                ipots=ip_arr,
                degeneracies=deg_arr,
                r_effs=reff_arr,
                leg_elements=elem_list,
            )
        )

    return groups
