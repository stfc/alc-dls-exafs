"""Unit tests for ``phase_pad`` and ``pathfinder`` (no JAX dependency)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from larch.xafs.feffdat import FeffDatFile

from md_exafs.pathfinder import enumerate_paths
from md_exafs.phase_pad import read_phase_pad, setkap

REF_DIR = (
    Path(__file__).resolve().parents[1] / "scripts" / "larch_example" / "feff_reference"
)


def test_setkap_known_edges() -> None:
    assert setkap(1) == (-1, 0)  # K edge
    assert setkap(4) == (-2, 1)  # L3 edge
    assert setkap(3) == (1, 1)  # L2 edge
    with pytest.raises(ValueError, match="Unsupported FEFF ihole"):
        setkap(99)


@pytest.mark.skipif(
    not (REF_DIR / "phase.pad").exists(), reason="FEFF reference fixtures absent"
)
def test_phase_pad_matches_feff0001_columns_no_jax() -> None:
    phase = read_phase_pad(REF_DIR / "phase.pad")
    fd = FeffDatFile(str(REF_DIR / "feff0001.dat"))

    n = len(fd.k)
    assert phase.ne1 == n
    assert np.allclose(phase.k_ang[:n], fd.k, atol=1e-6)
    assert np.allclose(phase.real_2phc[:n], fd.real_phc, atol=1e-4)
    assert np.allclose(phase.red_fact[:n], fd.red_fact, atol=1e-3)
    assert np.allclose(phase.lam_ang[:n], fd.lam, atol=1e-3)
    assert np.allclose(phase.rep_ang[:n], fd.rep, atol=1e-3)


@pytest.mark.skipif(
    not (REF_DIR / "phase.pad").exists(), reason="FEFF reference fixtures absent"
)
def test_pathfinder_pw_crit_pruning_and_exclude_hydrogen() -> None:
    phase = read_phase_pad(REF_DIR / "phase.pad")
    base = bulk("Fe", "bcc", a=2.87, cubic=True).repeat((3, 3, 3))

    groups_all = enumerate_paths(base, 0, phase, radius=4.5, max_nleg=4, pw_crit=0.0)
    groups_pruned = enumerate_paths(base, 0, phase, radius=4.5, max_nleg=4, pw_crit=5.0)

    n_all = sum(len(g.degeneracies) for g in groups_all)
    n_pruned = sum(len(g.degeneracies) for g in groups_pruned)
    assert n_all > 0
    assert 0 < n_pruned <= n_all

    # Adding an H atom should fail unless exclude_hydrogen=True
    # (H is not in the Fe2O3 phase.pad).
    with_h = Atoms(
        symbols=["Fe", "O", "H"],
        positions=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
        cell=[15.0, 15.0, 15.0],
        pbc=True,
    )
    with pytest.raises(ValueError, match="not in PhaseData"):
        enumerate_paths(
            with_h, 0, phase, radius=3.0, max_nleg=2, exclude_hydrogen=False
        )

    groups_no_h = enumerate_paths(
        with_h, 0, phase, radius=3.0, max_nleg=2, exclude_hydrogen=True
    )
    assert len(groups_no_h) == 1
    assert groups_no_h[0].leg_elements == [("Fe", "O")]
