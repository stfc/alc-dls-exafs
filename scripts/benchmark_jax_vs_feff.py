#!/usr/bin/env python3
"""Benchmark FEFF8L vs JAX Rehr-Albers MD-EXAFS backend: timing, CPU scaling, memory, and parity.

Supports:
- Built-in synthetic rattled FCC Cu and Hematite (alpha-Fe2O3) supercells
- Any real MD trajectory on disk via ``--trajectory <path> --absorber <spec>``

Reports:
1. Potential precomputation time (shared between FEFF8L reuse-potentials and JAX)
2. JAX cold-start (XLA JIT compile) vs steady-state throughput across worker counts
3. FEFF8L parallel subprocess throughput (with precomputed potentials)
4. Peak RSS memory usage
5. Exact parity metrics on the same tasks: path counts, chi(k) rel-L2 & correlation,
   and |chi(R)| rel-L2.
"""

from __future__ import annotations

import argparse
import os
import resource
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.io import read as ase_read

from md_exafs.execution import DEFAULT_K_GRID
from md_exafs.feff_input import (
    FeffConfig,
    build_feff_inp,
    make_potentials_feff_config,
)
from md_exafs.hdf5 import ArchiveReader
from md_exafs.jax_backend import run_jax_md_exafs
from md_exafs.pathfinder import enumerate_paths
from md_exafs.paths import read_paths_from_dir, total_chi
from md_exafs.phase_pad import read_phase_pad
from md_exafs.potentials import PotentialsManager
from md_exafs.rehr_albers import compute_paths_genfmt, evaluate_paths_chi
from md_exafs.spectra import xftf_arrays

REPO_ROOT = Path(__file__).resolve().parents[1]
HEMATITE_CIF = REPO_ROOT / "scripts" / "larch_example" / "Hematite.cif"


def _strip_corehole(path: Path) -> None:
    cleaned = [
        ln
        for ln in path.read_text(encoding="utf-8").splitlines()
        if not ln.strip().upper().startswith("COREHOLE")
    ]
    path.write_text("\n".join(cleaned) + "\n", encoding="utf-8")


def _peak_rss_mb() -> float:
    """Return peak RSS in MB (macOS ru_maxrss is bytes; Linux is KiB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if os.uname().sysname == "Darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def _precompute_site_potential(
    structure: Atoms,
    site_idx: int,
    cfg: FeffConfig,
    pot_dir: Path,
) -> Path:
    from larch.xafs.feffrunner import feff8l

    pot_dir.mkdir(parents=True, exist_ok=True)
    feff_inp = pot_dir / "feff.inp"
    build_feff_inp(
        structure,
        config=make_potentials_feff_config(cfg),
        absorber_idx=site_idx,
        output_path=feff_inp,
    )
    _strip_corehole(feff_inp)
    feff8l(folder=str(pot_dir), verbose=False)
    pad = pot_dir / "phase.pad"
    if not pad.exists():
        raise RuntimeError(f"FEFF8L failed to generate {pad}")
    return pad


def _run_feff_single_task(
    args: tuple[Any, ...],
) -> tuple[np.ndarray, dict[int, tuple[int, float]]]:
    """Top-level picklable worker for FEFF8L subprocess benchmark."""
    from larch.xafs.feffrunner import feff8l

    atoms, site_idx, pot_dir, work_dir, radius, nleg, criteria, k_grid = args
    work_dir.mkdir(parents=True, exist_ok=True)
    PotentialsManager.link_to_dir(pot_dir, work_dir, mode="symlink")
    path_cfg = FeffConfig(
        edge="K",
        radius=radius,
        nleg=nleg,
        s02=1.0,
        control="0 0 0 1 1 1",
        criteria=criteria,
        print="1 0 0 0 0 3",
    )
    feff_inp = work_dir / "feff.inp"
    build_feff_inp(atoms, config=path_cfg, absorber_idx=site_idx, output_path=feff_inp)
    _strip_corehole(feff_inp)
    feff8l(folder=str(work_dir), verbose=False)

    paths = read_paths_from_dir(work_dir, threshold=0.0)
    by_nl: dict[int, tuple[int, float]] = {}
    for p in paths:
        n_u, deg_s = by_nl.get(p.nlegs, (0, 0.0))
        by_nl[p.nlegs] = (n_u + 1, deg_s + p.degeneracy)
    chi = total_chi(paths, k_grid)
    return chi, by_nl


@dataclass
class BenchmarkResult:
    name: str
    n_frames: int
    n_sites: int
    radius: float
    nleg: int
    pot_precompute_s: float
    jax_jit_s: float
    jax_timings: dict[int, float]  # n_workers -> total wall time (s) for n_tasks
    feff_timings: dict[
        int, tuple[float, int]
    ]  # n_workers -> (wall time s, n_tasks_run)
    parity_tasks: int
    total_deg_exact: bool
    unique_counts_exact: bool
    chi_k_rel_l2: float
    chi_k_corr: float
    chi_r_rel_l2: float
    peak_rss_mb: float


def _build_synthetic_cu(n_frames: int, n_sites: int) -> tuple[list[Atoms], list[int]]:
    base = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((3, 3, 3))
    rng = np.random.default_rng(42)
    frames = []
    for _ in range(n_frames):
        f = base.copy()
        f.positions += rng.normal(0.0, 0.08, size=f.positions.shape)
        frames.append(f)
    return frames, list(range(min(n_sites, len(base))))


def _build_synthetic_hematite(
    n_frames: int, n_sites: int
) -> tuple[list[Atoms], list[int]]:
    if not HEMATITE_CIF.exists():
        raise FileNotFoundError(f"Hematite CIF not found at {HEMATITE_CIF}")
    base = ase_read(str(HEMATITE_CIF)).repeat((2, 2, 1))
    fe_indices = [i for i, s in enumerate(base.get_chemical_symbols()) if s == "Fe"]
    rng = np.random.default_rng(101)
    frames = []
    for _ in range(n_frames):
        f = base.copy()
        f.positions += rng.normal(0.0, 0.06, size=f.positions.shape)
        frames.append(f)
    return frames, fe_indices[: min(n_sites, len(fe_indices))]


def run_benchmark(
    name: str,
    frames: list[Atoms],
    site_indices: list[int],
    *,
    radius: float,
    nleg: int,
    workers_list: list[int],
    feff_tasks_cap: int,
    parity_tasks: int,
    pw_crit: float,
    cw_threshold: float,
) -> BenchmarkResult:
    k_grid = DEFAULT_K_GRID
    cfg = FeffConfig(edge="K", radius=radius, nleg=nleg, s02=1.0, print="1 0 0 0 0 3")
    n_tasks = len(frames) * len(site_indices)

    with tempfile.TemporaryDirectory(prefix="md_exafs_bench_") as tmp_str:
        tmp = Path(tmp_str)
        pot_root = tmp / "pots"

        # 1. Precompute FEFF8L potentials once per absorber site
        t0 = time.perf_counter()
        pot_dirs: dict[int, Path] = {}
        phase_pads: dict[int, Path] = {}
        for s_idx in site_indices:
            pdir = pot_root / f"site_{s_idx:04d}"
            pad = _precompute_site_potential(frames[0], s_idx, cfg, pdir)
            pot_dirs[s_idx] = pdir
            phase_pads[s_idx] = pad
        pot_s = time.perf_counter() - t0

        # 2. JAX cold-start JIT warmup (1 task)
        t_jit0 = time.perf_counter()
        run_jax_md_exafs(
            frames=frames[:1],
            absorber_indices=site_indices[:1],
            phase_pads=phase_pads[site_indices[0]],
            output_h5=tmp / "jax_warmup.h5",
            config=cfg,
            cw_threshold=cw_threshold,
            pw_crit=pw_crit,
            store_paths=True,
            n_workers=1,
            write_ensemble=True,
        )
        jax_jit_s = time.perf_counter() - t_jit0

        # 3. JAX steady-state scaling across worker counts
        jax_timings: dict[int, float] = {}
        for w in workers_list:
            out_h5 = tmp / f"jax_w{w}.h5"
            t_start = time.perf_counter()
            run_jax_md_exafs(
                frames=frames,
                absorber_indices=site_indices,
                phase_pads=phase_pads,
                output_h5=out_h5,
                config=cfg,
                cw_threshold=cw_threshold,
                pw_crit=pw_crit,
                store_paths=True,
                n_workers=w,
                write_ensemble=True,
            )
            jax_timings[w] = time.perf_counter() - t_start

        # 4. FEFF8L subprocess timings (capped at feff_tasks_cap to keep wall time reasonable)
        all_pairs = [
            (f_i, s_idx) for f_i in range(len(frames)) for s_idx in site_indices
        ]
        feff_pairs = all_pairs[: min(feff_tasks_cap, len(all_pairs))]
        feff_criteria = f"{cw_threshold:.1f} {pw_crit:.1f}"
        feff_timings: dict[int, tuple[float, int]] = {}
        for w in workers_list:
            run_dir = tmp / f"feff_w{w}"
            task_args = [
                (
                    frames[f_i],
                    s_idx,
                    pot_dirs[s_idx],
                    run_dir / f"f{f_i:04d}_s{s_idx:04d}",
                    radius,
                    nleg,
                    feff_criteria,
                    k_grid,
                )
                for f_i, s_idx in feff_pairs
            ]
            t_start = time.perf_counter()
            if w == 1:
                for ta in task_args:
                    _run_feff_single_task(ta)
            else:
                with ProcessPoolExecutor(max_workers=w) as ex:
                    list(ex.map(_run_feff_single_task, task_args))
            feff_timings[w] = (time.perf_counter() - t_start, len(feff_pairs))

        # 5. Exact parity check (CRITERIA 0.0 0.0, pw_crit=0.0) on `parity_tasks` tasks
        p_pairs = all_pairs[: min(parity_tasks, len(all_pairs))]
        feff_chis: list[np.ndarray] = []
        jax_chis: list[np.ndarray] = []
        total_deg_exact = True
        unique_counts_exact = True

        for idx, (f_i, s_idx) in enumerate(p_pairs):
            chi_f, by_nl_feff = _run_feff_single_task(
                (
                    frames[f_i],
                    s_idx,
                    pot_dirs[s_idx],
                    tmp / f"parity_{idx:03d}",
                    radius,
                    nleg,
                    "0.0 0.0",
                    k_grid,
                )
            )
            feff_chis.append(chi_f)

            phase = read_phase_pad(phase_pads[s_idx])
            groups = enumerate_paths(
                frames[f_i], s_idx, phase, radius=radius, max_nleg=nleg, pw_crit=0.0
            )
            by_nl_jax = {
                g.nleg: (len(g.degeneracies), float(np.sum(g.degeneracies)))
                for g in groups
            }
            if {nl: v[1] for nl, v in by_nl_jax.items()} != {
                nl: v[1] for nl, v in by_nl_feff.items()
            }:
                total_deg_exact = False
            if by_nl_jax != by_nl_feff:
                unique_counts_exact = False

            chi_j = np.zeros_like(k_grid)
            for g in groups:
                b = compute_paths_genfmt(
                    phase, g.coords, g.ipots, degeneracies=g.degeneracies
                )
                chi_j += np.sum(
                    evaluate_paths_chi(phase, b, g.degeneracies, k_grid), axis=0
                )
            jax_chis.append(chi_j)

        chi_feff_avg = np.mean(feff_chis, axis=0)
        chi_jax_avg = np.mean(jax_chis, axis=0)
        mk = (k_grid >= 3.0) & (k_grid <= 18.0)
        chi_k_rel_l2 = float(
            np.linalg.norm(chi_jax_avg[mk] - chi_feff_avg[mk])
            / np.linalg.norm(chi_feff_avg[mk])
        )
        chi_k_corr = float(np.corrcoef(chi_jax_avg[mk], chi_feff_avg[mk])[0, 1])

        ft_params = {"kmin": 3.0, "kmax": 16.0, "kweight": 2}
        ft_f = xftf_arrays(k_grid, chi_feff_avg, ft_params=ft_params)
        ft_j = xftf_arrays(k_grid, chi_jax_avg, ft_params=ft_params)
        r_grid = ft_f["r"]
        mr = (r_grid >= 1.0) & (r_grid <= 5.0)
        chi_r_rel_l2 = float(
            np.linalg.norm(ft_j["chir_mag"][mr] - ft_f["chir_mag"][mr])
            / np.linalg.norm(ft_f["chir_mag"][mr])
        )

        # Quick check that the last JAX archive is readable
        reader = ArchiveReader(tmp / f"jax_w{workers_list[-1]}.h5")
        assert len(reader.chi) == len(k_grid)

        return BenchmarkResult(
            name=name,
            n_frames=len(frames),
            n_sites=len(site_indices),
            radius=radius,
            nleg=nleg,
            pot_precompute_s=pot_s,
            jax_jit_s=jax_jit_s,
            jax_timings=jax_timings,
            feff_timings=feff_timings,
            parity_tasks=len(p_pairs),
            total_deg_exact=total_deg_exact,
            unique_counts_exact=unique_counts_exact,
            chi_k_rel_l2=chi_k_rel_l2,
            chi_k_corr=chi_k_corr,
            chi_r_rel_l2=chi_r_rel_l2,
            peak_rss_mb=_peak_rss_mb(),
        )


def _print_result(res: BenchmarkResult) -> None:
    n_tasks = res.n_frames * res.n_sites
    print(
        f"\n### {res.name} ({res.n_frames} frames x {res.n_sites} sites = {n_tasks} tasks, R={res.radius} Å, nleg={res.nleg})"
    )
    print(
        f"- Potential precompute ({res.n_sites} site(s)): **{res.pot_precompute_s:.2f} s**"
    )
    print(f"- JAX cold-start (1 task incl. XLA JIT): **{res.jax_jit_s:.2f} s**")
    print(f"- Peak RSS (driver process): **{res.peak_rss_mb:.1f} MB**")
    print(
        f"- Parity ({res.parity_tasks} tasks, CRITERIA 0.0 0.0): "
        f"total degeneracy exact = **{res.total_deg_exact}** "
        f"(unique merged count exact = {res.unique_counts_exact}), "
        f"χ(k) rel-L2 = **{res.chi_k_rel_l2:.4e}** (r = {res.chi_k_corr:.6f}), "
        f"|χ(R)| rel-L2 = **{res.chi_r_rel_l2:.4e}**"
    )
    print()
    print(
        "| Workers | JAX total (s) | JAX ms/task | FEFF8L ms/task (measured) | Speedup (FEFF / JAX) |"
    )
    print(
        "|--------:|--------------:|------------:|--------------------------:|---------------------:|"
    )
    for w in sorted(res.jax_timings.keys()):
        j_s = res.jax_timings[w]
        j_ms = (j_s / n_tasks) * 1e3
        f_s, f_n = res.feff_timings[w]
        f_ms = (f_s / f_n) * 1e3
        speedup = f_ms / j_ms if j_ms > 0 else float("inf")
        print(
            f"| {w:7d} | {j_s:13.2f} | {j_ms:11.1f} | {f_ms:11.1f} ({f_n} tasks) | {speedup:19.1f}x |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark FEFF8L vs JAX MD-EXAFS backend."
    )
    parser.add_argument(
        "--trajectory", type=Path, default=None, help="Optional real MD trajectory file"
    )
    parser.add_argument(
        "--absorber",
        type=str,
        default=None,
        help="Element symbol for --trajectory (e.g. Cu, Fe)",
    )
    parser.add_argument(
        "--frames", type=int, default=25, help="Number of frames (default: 25)"
    )
    parser.add_argument(
        "--sites", type=int, default=4, help="Number of absorber sites (default: 4)"
    )
    parser.add_argument(
        "--radius", type=float, default=5.0, help="Cluster radius in Å (default: 5.0)"
    )
    parser.add_argument(
        "--nleg", type=int, default=4, help="Max number of legs (default: 4)"
    )
    parser.add_argument(
        "--workers",
        type=str,
        default="1,4,8",
        help="Comma-separated worker counts (default: 1,4,8)",
    )
    parser.add_argument(
        "--feff-cap",
        type=int,
        default=16,
        help="Max tasks to run with FEFF8L per worker count (default: 16)",
    )
    parser.add_argument(
        "--parity-tasks",
        type=int,
        default=4,
        help="Number of tasks for exact CRITERIA 0.0 0.0 parity check (default: 4)",
    )
    parser.add_argument(
        "--pw-crit",
        type=float,
        default=0.0,
        help="Plane-wave pre-filter % (default: 0.0)",
    )
    parser.add_argument(
        "--cw-threshold",
        type=float,
        default=4.0,
        help="Curved-wave threshold % (default: 4.0)",
    )
    parser.add_argument(
        "--skip-hematite", action="store_true", help="Skip built-in Hematite benchmark"
    )
    args = parser.parse_args()

    workers_list = [int(x.strip()) for x in args.workers.split(",") if x.strip()]
    print(f"Host CPUs: {os.cpu_count()} | Workers sweep: {workers_list}")

    if args.trajectory is not None:
        raw = ase_read(str(args.trajectory), index=":")
        frames = raw if isinstance(raw, list) else [raw]
        frames = frames[: args.frames]
        syms = frames[0].get_chemical_symbols()
        elem = args.absorber or syms[0]
        sites = [i for i, s in enumerate(syms) if s == elem][: args.sites]
        if not sites:
            raise ValueError(
                f"No atoms with symbol {elem!r} found in {args.trajectory}"
            )
        res = run_benchmark(
            f"Real MD ({args.trajectory.name}, {elem})",
            frames,
            sites,
            radius=args.radius,
            nleg=args.nleg,
            workers_list=workers_list,
            feff_tasks_cap=args.feff_cap,
            parity_tasks=args.parity_tasks,
            pw_crit=args.pw_crit,
            cw_threshold=args.cw_threshold,
        )
        _print_result(res)
        return

    cu_frames, cu_sites = _build_synthetic_cu(args.frames, args.sites)
    res_cu = run_benchmark(
        "Rattled FCC Cu (3x3x3, 108 atoms)",
        cu_frames,
        cu_sites,
        radius=args.radius,
        nleg=args.nleg,
        workers_list=workers_list,
        feff_tasks_cap=args.feff_cap,
        parity_tasks=args.parity_tasks,
        pw_crit=args.pw_crit,
        cw_threshold=args.cw_threshold,
    )
    _print_result(res_cu)

    if not args.skip_hematite and HEMATITE_CIF.exists():
        hem_frames, hem_sites = _build_synthetic_hematite(args.frames, args.sites)
        res_hem = run_benchmark(
            "Rattled Hematite Fe2O3 (2x2x1, Fe K-edge)",
            hem_frames,
            hem_sites,
            radius=args.radius,
            nleg=args.nleg,
            workers_list=workers_list,
            feff_tasks_cap=args.feff_cap,
            parity_tasks=args.parity_tasks,
            pw_crit=args.pw_crit,
            cw_threshold=args.cw_threshold,
        )
        _print_result(res_hem)


if __name__ == "__main__":
    main()
