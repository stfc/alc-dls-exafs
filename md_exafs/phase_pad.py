"""Parser for FEFF8.5L ``phase.pad`` (Packed ASCII Data) files.

Implements the PAD decoding from ``padlib.f`` and layout from ``rdxsph.f`` /
``genfmt_prep.f`` (FEFF8.5L, BSD-licensed) so that precomputed potentials and
scattering phase shifts can be loaded once into memory without spawning FEFF.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Exact FEFF8.5L constants (src/HEADERS/const.h)
BOHR: float = 0.52917721067
RYD: float = 13.60569301
HART: float = 2.0 * RYD

# PAD format constants (src/COMMON/padlib.h)
_IBASE: int = 90
_IOFF: int = 37
_IBAS2: int = _IBASE // 2


def setkap(ihole: int) -> tuple[int, int]:
    """Map FEFF core-hole index ``ihole`` to ``(kinit, linit)``.

    Matches ``src/COMMON/setkap.f`` in FEFF8.5L.
    """
    if ihole <= 2 or ihole in (5, 10, 17, 24, 27):
        return -1, 0
    if ihole in (3, 6, 11, 18, 25, 30):
        return 1, 1
    if ihole in (4, 7, 12, 19, 26):
        return -2, 1
    if ihole in (8, 13, 20):
        return 2, 2
    if ihole in (9, 14, 21, 28):
        return -3, 2
    if ihole in (15, 22):
        return 3, 3
    if ihole in (16, 23):
        return -4, 3
    raise ValueError(f"Unsupported FEFF ihole index: {ihole}")


def _unpad_tokens(tokens: list[str], npack: int) -> np.ndarray:
    """Vectorized PAD decoder matching ``unpad`` in ``padlib.f``."""
    if not tokens:
        return np.empty(0, dtype=np.float64)
    raw = "".join(tokens).encode("ascii")
    arr = (
        np.frombuffer(raw, dtype=np.uint8).reshape(len(tokens), npack).astype(np.int32)
    )
    c0 = arr[:, 0] - _IOFF
    c1 = arr[:, 1] - _IOFF
    iexp = c0 - _IBAS2
    isgn = (c1 % 2) * 2 - 1
    itmp = c1 // 2
    total = itmp.astype(np.float64) / (_IBASE**2)
    for i in range(npack - 1, 1, -1):
        total = total + (arr[:, i] - _IOFF).astype(np.float64) / (_IBASE ** (i + 1))
    return 2.0 * isgn * _IBASE * total * (10.0 ** iexp.astype(np.float64))


def _read_pad_real(
    lines: list[str], idx: int, npack: int, npts: int
) -> tuple[np.ndarray, int]:
    """Read ``npts`` real values from ``!``-prefixed PAD lines."""
    tokens: list[str] = []
    while len(tokens) < npts:
        line = lines[idx].strip()
        idx += 1
        if not line or line[0] != "!":
            raise ValueError(f"Expected '!' real PAD line at line {idx}, got {line!r}")
        payload = line[1:]
        ndline = len(payload) // npack
        for j in range(ndline):
            tokens.append(payload[j * npack : (j + 1) * npack])
            if len(tokens) == npts:
                break
    return _unpad_tokens(tokens, npack), idx


def _read_pad_complex(
    lines: list[str], idx: int, npack: int, npts: int
) -> tuple[np.ndarray, int]:
    """Read ``npts`` complex values from ``$``-prefixed PAD lines."""
    re_tokens: list[str] = []
    im_tokens: list[str] = []
    step = 2 * npack
    while len(re_tokens) < npts:
        line = lines[idx].strip()
        idx += 1
        if not line or line[0] != "$":
            raise ValueError(
                f"Expected '$' complex PAD line at line {idx}, got {line!r}"
            )
        payload = line[1:]
        ndline = len(payload) // step
        for j in range(ndline):
            base = j * step
            re_tokens.append(payload[base : base + npack])
            im_tokens.append(payload[base + npack : base + step])
            if len(re_tokens) == npts:
                break
    re_vals = _unpad_tokens(re_tokens, npack)
    im_vals = _unpad_tokens(im_tokens, npack)
    return re_vals + 1j * im_vals, idx


@dataclass(frozen=True)
class PhaseData:
    """In-memory representation of a FEFF8.5L ``phase.pad`` file.

    All internal energies and momenta are stored in FEFF code units (Hartree
    and Bohr⁻¹), alongside derived Angstrom⁻¹ quantities matching the columns
    of ``feffNNNN.dat``.
    """

    nsp: int
    ne: int
    ne1: int
    ne3: int
    nph: int  # Max potential index (total potentials = nph + 1, indices 0..nph)
    ihole: int
    ik0: int  # 1-based Fortran index of k=0 (edge)
    ixc: int
    rs: float
    vint: float
    rnrmav: float
    xmu: float
    edge: float

    kinit: int
    linit: int
    ilinit: int  # linit + 1
    ll_central: int  # Signed central-atom l index used for phc

    iz: np.ndarray  # (nph+1,) int
    potlbl: tuple[str, ...]  # (nph+1,)
    lmax0: np.ndarray  # (nph+1,) int
    lmax: np.ndarray  # (ne, nph+1) int, non-zero phase cutoff
    lmaxp1: int  # max(lmax) + 1
    ltot_max: int  # max(lmax0)

    em: np.ndarray  # (ne,) complex128, Hartree
    eref: np.ndarray  # (nsp, ne) complex128, Hartree
    # ph_padded has shape (nsp, nph+1, ne, 2*ltot_max+1) where index (ll + ltot_max)
    # corresponds to signed l = -ltot_max .. +ltot_max
    ph: np.ndarray
    rkk: np.ndarray  # (nsp, 8, ne) complex128

    # Derived spin-averaged / spin-1 momentum arrays (FEFF code units, Bohr⁻¹)
    xk: np.ndarray  # (ne,) float64
    ck: np.ndarray  # (ne,) complex128
    phc: np.ndarray  # (ne,) complex128, central atom phase shift

    # Path-independent feffNNNN.dat columns in Angstrom / Angstrom⁻¹ units
    k_ang: np.ndarray  # (ne,) float64, Å⁻¹
    real_2phc: np.ndarray  # (ne,) float64, rad (unwrapped + l0*pi)
    red_fact: np.ndarray  # (ne,) float64
    lam_ang: np.ndarray  # (ne,) float64, Å
    rep_ang: np.ndarray  # (ne,) float64, Å⁻¹


def _unwrap_pijump(arr: np.ndarray) -> np.ndarray:
    """Match FEFF's ``pijump`` 2*pi phase unwrapping."""
    out = arr.astype(np.float64, copy=True)
    two_pi = 2.0 * np.pi
    for i in range(1, len(out)):
        diff = out[i] - out[i - 1]
        if diff > np.pi:
            out[i:] -= two_pi * np.floor((diff + np.pi) / two_pi)
        elif diff < -np.pi:
            out[i:] += two_pi * np.floor((-diff + np.pi) / two_pi)
    return out


def read_phase_pad(path: Path | str) -> PhaseData:
    """Parse a FEFF8.5L ``phase.pad`` file into a :class:`PhaseData` object."""
    lines = Path(path).read_text(encoding="ascii").splitlines()
    header = lines[0].split()
    nsp = int(header[0])
    ne = int(header[1])
    ne1 = int(header[2])
    ne3 = int(header[3])
    nph = int(header[4])
    ihole = int(header[5])
    ik0 = int(header[6])
    npadx = int(header[7])
    ixc = int(header[8])
    rs = float(header[9])
    vint = float(header[10])

    idx = 1
    dum, idx = _read_pad_real(lines, idx, npadx, 3)
    rnrmav, xmu, edge = float(dum[0]), float(dum[1]), float(dum[2])

    em, idx = _read_pad_complex(lines, idx, npadx, ne)
    eref_flat, idx = _read_pad_complex(lines, idx, npadx, ne * nsp)
    eref = eref_flat.reshape(nsp, ne)

    lmax0 = np.zeros(nph + 1, dtype=np.int32)
    iz = np.zeros(nph + 1, dtype=np.int32)
    potlbl_list: list[str] = []
    raw_ph: list[list[np.ndarray]] = []

    for iph in range(nph + 1):
        parts = lines[idx].split()
        idx += 1
        l0 = int(parts[0])
        z_val = int(parts[1])
        lbl = parts[2] if len(parts) >= 3 else ""
        lmax0[iph] = l0
        iz[iph] = z_val
        potlbl_list.append(lbl)
        pot_spins: list[np.ndarray] = []
        n_ll = 2 * l0 + 1
        for _isp in range(nsp):
            vals, idx = _read_pad_complex(lines, idx, npadx, ne * n_ll)
            pot_spins.append(vals.reshape(ne, n_ll))
        raw_ph.append(pot_spins)

    rkk_flat, idx = _read_pad_complex(lines, idx, npadx, ne * 8 * nsp)
    rkk = rkk_flat.reshape(nsp, 8, ne)

    ltot_max = int(np.max(lmax0))
    ph = np.zeros((nsp, nph + 1, ne, 2 * ltot_max + 1), dtype=np.complex128)
    for iph in range(nph + 1):
        l0 = int(lmax0[iph])
        offset = ltot_max - l0
        for isp in range(nsp):
            ph[isp, iph, :, offset : offset + 2 * l0 + 1] = raw_ph[iph][isp]

    # Active lmax per (ie, iph), matching rdxsph.f (phmin = 1e-7)
    phmin = 1.0e-7
    lmax = np.zeros((ne, nph + 1), dtype=np.int32)
    lmaxp1 = 0
    for iph in range(nph + 1):
        l0 = int(lmax0[iph])
        for ie in range(ne):
            active = 0
            for il in range(l0, -1, -1):
                s0 = abs(np.sin(ph[0, iph, ie, ltot_max + il]))
                s1 = abs(np.sin(ph[nsp - 1, iph, ie, ltot_max + il]))
                if s0 > phmin or s1 > phmin:
                    active = il
                    break
            lmax[ie, iph] = active
            if active + 1 > lmaxp1:
                lmaxp1 = active + 1

    kinit, linit = setkap(ihole)
    ilinit = linit + 1
    ll_central = -(linit + 1) if kinit < 0 else (linit + 1)

    # Momentum grids matching genfmt_prep.f
    de = np.real(em) - edge
    xk = np.where(de < 0.0, -np.sqrt(np.abs(2.0 * de)), np.sqrt(np.abs(2.0 * de)))
    eref_avg = eref[0] if nsp == 1 else 0.5 * (eref[0] + eref[nsp - 1])
    ck = np.sqrt(2.0 * (em - eref_avg))

    ph_avg_0 = ph[0, 0] if nsp == 1 else 0.5 * (ph[0, 0] + ph[nsp - 1, 0])
    phc = ph_avg_0[:, ltot_max + ll_central]

    # Path-independent feffNNNN.dat columns (matching feffdt.f)
    eps = 1.0e-16
    im_ck = np.imag(ck)
    xlam = np.where(
        np.abs(im_ck) > eps, 1.0 / np.where(np.abs(im_ck) > eps, im_ck, 1.0), 1.0e10
    )
    red_fact = np.exp(-2.0 * np.imag(phc))
    cdelt = _unwrap_pijump(2.0 * np.real(phc))
    real_2phc = cdelt + ilinit * np.pi

    return PhaseData(
        nsp=nsp,
        ne=ne,
        ne1=ne1,
        ne3=ne3,
        nph=nph,
        ihole=ihole,
        ik0=ik0,
        ixc=ixc,
        rs=rs,
        vint=vint,
        rnrmav=rnrmav,
        xmu=xmu,
        edge=edge,
        kinit=kinit,
        linit=linit,
        ilinit=ilinit,
        ll_central=ll_central,
        iz=iz,
        potlbl=tuple(potlbl_list),
        lmax0=lmax0,
        lmax=lmax,
        lmaxp1=lmaxp1,
        ltot_max=ltot_max,
        em=em,
        eref=eref,
        ph=ph,
        rkk=rkk,
        xk=xk,
        ck=ck,
        phc=phc,
        k_ang=xk / BOHR,
        real_2phc=real_2phc,
        red_fact=red_fact,
        lam_ang=xlam * BOHR,
        rep_ang=np.real(ck) / BOHR,
    )
