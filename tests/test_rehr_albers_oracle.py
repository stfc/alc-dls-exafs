"""Oracle validation tests for ``phase_pad`` and JAX Rehr-Albers ``genfmt``.

Compares our in-memory ``phase.pad`` parser and JAX ``compute_paths_genfmt``
directly against the FEFF8.5L reference run in
``scripts/larch_example/feff_reference/`` across all 224 paths (2-leg SS
through 5-leg MS) and full reconstructed ``chi(k)``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from larch.xafs.feffdat import FeffDatFile  # noqa: E402

from md_exafs.paths import PathResult, parse_files_dat, total_chi  # noqa: E402
from md_exafs.phase_pad import read_phase_pad  # noqa: E402
from md_exafs.rehr_albers import compute_paths_genfmt  # noqa: E402

REF_DIR = (
    Path(__file__).resolve().parents[1] / "scripts" / "larch_example" / "feff_reference"
)


@pytest.mark.skipif(
    not (REF_DIR / "phase.pad").exists(), reason="FEFF reference fixtures absent"
)
def test_phase_pad_matches_feff0001_columns() -> None:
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
def test_rehr_albers_matches_all_reference_paths_and_chi() -> None:
    phase = read_phase_pad(REF_DIR / "phase.pad")
    files_meta = parse_files_dat(REF_DIR)
    chi_ref_data = np.loadtxt(REF_DIR / "chi.dat", comments="#")
    k_grid = chi_ref_data[:, 0]

    by_nleg: dict[int, list[tuple[str, FeffDatFile, np.ndarray, np.ndarray]]] = {}
    larch_paths: list[PathResult] = []
    for p in sorted(REF_DIR.glob("feff[0-9][0-9][0-9][0-9].dat")):
        fd = FeffDatFile(str(p))
        coords = np.array(
            [[float(x) for x in g[4:7]] for g in fd.geom], dtype=np.float64
        )
        ipots = np.array([int(g[2]) for g in fd.geom], dtype=np.int32)
        by_nleg.setdefault(int(fd.nleg), []).append((p.name, fd, coords, ipots))
        larch_paths.append(
            PathResult(
                frame_idx=0,
                site_idx=0,
                r_eff=float(fd.reff),
                nlegs=int(fd.nleg),
                degeneracy=float(fd.degen),
                scatterer="X",
                cw_ratio=100.0,
                k=np.asarray(fd.k, dtype=np.float64),
                feff_data=np.column_stack(
                    [fd.real_phc, fd.mag_feff, fd.pha_feff, fd.red_fact, fd.lam, fd.rep]
                ),
            )
        )

    ne1 = phase.ne1
    k_native = phase.k_ang[:ne1]
    jax_paths: list[PathResult] = []
    xportx_ref: float | None = None

    for nleg, items in sorted(by_nleg.items()):
        coords = np.stack([it[2] for it in items], axis=0)
        ipots = np.stack([it[3] for it in items], axis=0)
        degs = np.array([it[1].degen for it in items], dtype=np.float64)
        res = compute_paths_genfmt(
            phase, coords, ipots, degeneracies=degs, xportx=xportx_ref
        )
        if xportx_ref is None:
            xportx_ref = float(res.xport[0] * degs[0])

        for i, (fname, fd, _, _) in enumerate(items):
            # Compare mag_feff and pha_feff for k > 0 (k=0 is 0/0 in cfms)
            mag_ref = np.asarray(fd.mag_feff, dtype=np.float64)[1:]
            mag_got = res.mag_feff[i, 1:]
            mag_rel = np.max(
                np.abs(mag_got - mag_ref) / np.maximum(np.abs(mag_ref), 1e-6)
            )
            assert mag_rel < 5e-3, f"{fname} (nleg={nleg}): mag_rel={mag_rel}"

            pha_ref = np.asarray(fd.pha_feff, dtype=np.float64)[1:]
            pha_got = res.pha_feff[i, 1:]
            dpha = (pha_got - pha_ref + np.pi) % (2.0 * np.pi) - np.pi
            assert np.max(np.abs(dpha)) < 1e-2, f"{fname} (nleg={nleg}): max dpha"

            if fname in files_meta:
                assert abs(res.cw_ratio[i] - files_meta[fname]["cw_ratio"]) < 0.02

            feff_data = np.column_stack(
                [
                    phase.real_2phc[:ne1],
                    res.mag_feff[i],
                    res.pha_feff[i],
                    phase.red_fact[:ne1],
                    phase.lam_ang[:ne1],
                    phase.rep_ang[:ne1],
                ]
            )
            jax_paths.append(
                PathResult(
                    frame_idx=0,
                    site_idx=0,
                    r_eff=float(res.r_eff_ang[i]),
                    nlegs=nleg,
                    degeneracy=float(degs[i]),
                    scatterer="X",
                    cw_ratio=float(res.cw_ratio[i]),
                    k=k_native,
                    feff_data=feff_data,
                )
            )

    chi_larch = total_chi(larch_paths, k_grid)
    chi_jax = total_chi(jax_paths, k_grid)
    mask = (k_grid >= 2.0) & (k_grid <= 16.0)
    rms = float(np.sqrt(np.mean((chi_jax[mask] - chi_larch[mask]) ** 2)))
    assert rms < 1e-4, f"Reconstructed chi(k) RMS error too large: {rms}"


@pytest.mark.skipif(
    not (REF_DIR / "phase.pad").exists(), reason="FEFF reference fixtures absent"
)
def test_run_jax_md_exafs_end_to_end_hdf5(tmp_path: Path) -> None:
    """Verify zero-temp-file JAX backend produces valid ensemble_results.h5."""
    from ase.build import bulk

    from md_exafs.feff_input import FeffConfig
    from md_exafs.hdf5 import ArchiveReader
    from md_exafs.jax_backend import run_jax_md_exafs

    # Build a small 2-frame rattled Fe2O3-like or Fe cluster using reference phase.pad (Fe + O)
    base = bulk("Fe", "bcc", a=2.87, cubic=True).repeat((3, 3, 3))
    rng = np.random.default_rng(7)
    frames = []
    for _ in range(3):
        f = base.copy()
        f.positions += rng.normal(0.0, 0.05, size=f.positions.shape)
        frames.append(f)

    shard_h5 = tmp_path / "batch_shard.h5"
    out_h5 = tmp_path / "ensemble_results.h5"
    cfg = FeffConfig(edge="K", radius=4.0, nleg=3, s02=1.0)

    # 1. Batch shard output (preserves raw per-task PathResult records)
    run_jax_md_exafs(
        frames=frames,
        absorber_indices=[0, 1],
        phase_pads=REF_DIR / "phase.pad",
        output_h5=shard_h5,
        config=cfg,
        cw_threshold=4.0,
        pw_crit=0.0,
        store_paths=True,
        write_ensemble=False,
    )
    shard_reader = ArchiveReader(shard_h5)
    raw_paths = list(shard_reader.iter_paths())
    assert len(raw_paths) > 0
    assert any(p.nlegs == 2 for p in raw_paths)
    assert any(p.nlegs == 3 for p in raw_paths)

    # 2. Consolidated ensemble archive output
    written = run_jax_md_exafs(
        frames=frames,
        absorber_indices=[0, 1],
        phase_pads=REF_DIR / "phase.pad",
        output_h5=out_h5,
        config=cfg,
        cw_threshold=4.0,
        pw_crit=0.0,
        store_paths=True,
        write_ensemble=True,
    )
    assert written == out_h5
    assert out_h5.exists()

    reader = ArchiveReader(out_h5)
    assert len(reader.k) == 399
    assert np.all(np.isfinite(reader.chi))
    assert np.max(np.abs(reader.chi)) > 0.01
    top_paths = reader.get_top_paths()
    assert len(top_paths) > 0


def test_numerical_equivalence_vs_feff8l_criteria_zero(tmp_path: Path) -> None:
    """Verify exact path counts and numerical chi(k) equivalence vs FEFF8L CRITERIA 0.0 0.0."""
    from ase.build import bulk
    from larch.xafs.feffrunner import feff8l

    from md_exafs.feff_input import (
        FeffConfig,
        build_feff_inp,
        make_potentials_feff_config,
    )
    from md_exafs.pathfinder import enumerate_paths
    from md_exafs.paths import read_paths_from_dir, total_chi
    from md_exafs.potentials import PotentialsManager
    from md_exafs.rehr_albers import evaluate_paths_chi

    atoms = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((3, 3, 3))
    rng = np.random.default_rng(42)
    rattled = atoms.copy()
    rattled.positions += rng.normal(0.0, 0.08, size=rattled.positions.shape)

    pot_dir = tmp_path / "pot"
    snap_dir = tmp_path / "snap"
    pot_dir.mkdir()
    snap_dir.mkdir()

    def _strip_corehole(p: Path) -> None:
        cleaned = [
            ln
            for ln in p.read_text(encoding="utf-8").splitlines()
            if not ln.strip().upper().startswith("COREHOLE")
        ]
        p.write_text("\n".join(cleaned) + "\n", encoding="utf-8")

    base_cfg = FeffConfig(edge="K", radius=4.5, nleg=4, s02=1.0, print="1 0 0 0 0 3")
    pot_inp = pot_dir / "feff.inp"
    build_feff_inp(
        atoms,
        config=make_potentials_feff_config(base_cfg),
        absorber_idx=0,
        output_path=pot_inp,
    )
    _strip_corehole(pot_inp)
    feff8l(folder=str(pot_dir), verbose=False)

    PotentialsManager.link_to_dir(pot_dir, snap_dir)
    path_cfg = FeffConfig(
        edge="K",
        radius=4.5,
        nleg=4,
        s02=1.0,
        control="0 0 0 1 1 1",
        criteria="0.0 0.0",
        print="1 0 0 0 0 3",
    )
    snap_inp = snap_dir / "feff.inp"
    build_feff_inp(rattled, config=path_cfg, absorber_idx=0, output_path=snap_inp)
    _strip_corehole(snap_inp)
    feff8l(folder=str(snap_dir), verbose=False)

    chi_feff = np.loadtxt(snap_dir / "chi.dat", comments="#")
    k_grid, chi_ref = chi_feff[:, 0], chi_feff[:, 1]
    feff_paths = read_paths_from_dir(snap_dir, threshold=0.0)
    by_nl_feff: dict[int, tuple[int, float]] = {}
    for p in feff_paths:
        n_u, deg_s = by_nl_feff.get(p.nlegs, (0, 0.0))
        by_nl_feff[p.nlegs] = (n_u + 1, deg_s + p.degeneracy)

    phase = read_phase_pad(pot_dir / "phase.pad")
    groups = enumerate_paths(rattled, 0, phase, radius=4.5, max_nleg=4, pw_crit=0.0)
    by_nl_jax = {
        g.nleg: (len(g.degeneracies), float(np.sum(g.degeneracies))) for g in groups
    }

    # Exact path count & degeneracy parity across all legs
    assert by_nl_jax == by_nl_feff

    chi_jax = np.zeros_like(k_grid)
    for g in groups:
        b = compute_paths_genfmt(phase, g.coords, g.ipots, degeneracies=g.degeneracies)
        chi_jax += np.sum(evaluate_paths_chi(phase, b, g.degeneracies, k_grid), axis=0)

    chi_feff_dat = total_chi(feff_paths, k_grid)
    m3 = (k_grid >= 3.0) & (k_grid <= 18.0)

    rel_vs_dat = float(
        np.linalg.norm(chi_jax[m3] - chi_feff_dat[m3])
        / np.linalg.norm(chi_feff_dat[m3])
    )
    rel_vs_chi = float(
        np.linalg.norm(chi_jax[m3] - chi_ref[m3]) / np.linalg.norm(chi_ref[m3])
    )
    corr_vs_chi = float(np.corrcoef(chi_jax[m3], chi_ref[m3])[0, 1])

    assert rel_vs_dat < 3e-3, (
        f"JAX vs total_chi(feffNNNN.dat) rel L2 too high: {rel_vs_dat}"
    )
    assert rel_vs_chi < 8e-3, f"JAX vs FEFF chi.dat rel L2 too high: {rel_vs_chi}"
    assert corr_vs_chi > 0.9999, f"JAX vs FEFF chi.dat corr too low: {corr_vs_chi}"


@pytest.mark.skipif(
    not (REF_DIR / "phase.pad").exists(), reason="FEFF reference fixtures absent"
)
def test_compute_paths_genfmt_empty_batch() -> None:
    phase = read_phase_pad(REF_DIR / "phase.pad")
    empty_coords = np.empty((0, 2, 3), dtype=np.float64)
    empty_ipots = np.empty((0, 2), dtype=np.int32)
    res = compute_paths_genfmt(phase, empty_coords, empty_ipots)
    assert res.r_eff_ang.shape == (0,)
    assert res.cchi.shape == (0, phase.ne1)
    assert res.mag_feff.shape == (0, phase.ne1)
    assert res.cw_ratio.shape == (0,)


@pytest.mark.skipif(
    not (REF_DIR / "phase.pad").exists(), reason="FEFF reference fixtures absent"
)
def test_run_jax_md_exafs_multiprocess_and_per_site_phase_pads(tmp_path: Path) -> None:
    """Verify multi-worker CPU spawn path and per-site phase_pads mapping match serial run."""
    from ase.build import bulk

    from md_exafs.feff_input import FeffConfig
    from md_exafs.hdf5 import ArchiveReader
    from md_exafs.jax_backend import run_jax_md_exafs

    base = bulk("Fe", "bcc", a=2.87, cubic=True).repeat((3, 3, 3))
    rng = np.random.default_rng(13)
    frames = []
    for _ in range(3):
        f = base.copy()
        f.positions += rng.normal(0.0, 0.05, size=f.positions.shape)
        frames.append(f)

    pad = REF_DIR / "phase.pad"
    per_site_pads = {0: pad, 1: pad}
    cfg = FeffConfig(edge="K", radius=3.5, nleg=3, s02=1.0)

    serial_h5 = tmp_path / "serial.h5"
    mp_h5 = tmp_path / "mp.h5"
    progress_counts: list[int] = []

    run_jax_md_exafs(
        frames=frames,
        absorber_indices=[0, 1],
        phase_pads=per_site_pads,
        output_h5=serial_h5,
        config=cfg,
        n_workers=1,
        write_ensemble=True,
    )
    run_jax_md_exafs(
        frames=frames,
        absorber_indices=[0, 1],
        phase_pads=per_site_pads,
        output_h5=mp_h5,
        config=cfg,
        n_workers=2,
        write_ensemble=True,
        progress_callback=progress_counts.append,
    )

    assert sum(progress_counts) == len(frames) * 2
    r_serial = ArchiveReader(serial_h5)
    r_mp = ArchiveReader(mp_h5)
    assert np.allclose(r_serial.chi, r_mp.chi, atol=1e-10)


def test_cli_backend_validation(tmp_path: Path) -> None:
    """Verify CLI rejects invalid --backend and missing --phase-pad cleanly."""
    from ase.build import bulk
    from ase.io import write as ase_write
    from typer.testing import CliRunner

    from md_exafs.cli import app

    xyz_path = tmp_path / "cu.xyz"
    ase_write(xyz_path, bulk("Cu", "fcc", a=3.615, cubic=True))
    runner = CliRunner()

    res_bad = runner.invoke(
        app,
        [
            "pipeline",
            str(xyz_path),
            "Cu",
            "--output",
            str(tmp_path / "out1"),
            "--backend",
            "invalid_backend",
        ],
    )
    assert res_bad.exit_code != 0
    assert "--backend must be 'feff' or 'jax'" in res_bad.output

    res_missing_pad = runner.invoke(
        app,
        [
            "pipeline",
            str(xyz_path),
            "Cu",
            "--output",
            str(tmp_path / "out2"),
            "--backend",
            "jax",
            "--phase-pad",
            str(tmp_path / "does_not_exist.pad"),
        ],
    )
    assert res_missing_pad.exit_code != 0
    assert "not found" in res_missing_pad.output
