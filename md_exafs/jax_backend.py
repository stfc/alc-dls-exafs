"""Zero-temp-file, JAX-accelerated MD-EXAFS execution backend.

Replaces per-frame FEFF8L subprocesses, temporary directories, ``feff.inp``
materialization, and ``feffNNNN.dat`` ASCII parsing with an in-memory pipeline:

1. Parse precomputed ``phase.pad`` once per absorber site.
2. Enumerate SS + MS paths directly from ASE ``Atoms`` via :mod:`md_exafs.pathfinder`.
3. Batch paths across ``(frame, site)`` chunks by ``nleg`` and evaluate exact
   curved-wave Rehr-Albers ``genfmt`` + ``ff2chi`` on CPU (multi-process) or
   GPU (single-process batched) via :mod:`md_exafs.rehr_albers`.
4. Stream results directly into standard ``md_exafs`` HDF5 archives
   (:class:`~md_exafs.hdf5.BatchShardWriter` / :func:`~md_exafs.execution.merge_shards`).
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import queue
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

from .execution import DEFAULT_K_GRID, merge_shards
from .feff_input import FeffConfig
from .hdf5 import BatchShardWriter
from .pathfinder import EnumeratedPathGroup, enumerate_paths
from .paths import PathResult
from .phase_pad import PhaseData, read_phase_pad

logger = logging.getLogger("md_exafs.jax_backend")


@dataclass
class _TaskSlice:
    frame_idx: int
    site_idx: int
    absorber_element: str
    phase_key: int
    groups: list[EnumeratedPathGroup]


def _path_geometry_meta(
    coords: np.ndarray, leg_elements: tuple[str, ...]
) -> tuple[str, float | None, tuple[float, ...], tuple[float, ...] | None]:
    """Compute ``(scatterer, angle, rlegs, betas)`` matching ``read_feff_path_dat``."""
    nleg = coords.shape[0]
    scatterer = "-".join(sorted(leg_elements[1:])) if nleg >= 2 else "?"

    # 3-body internal angle (matches paths.py lines 176-193)
    angle: float | None = None
    if nleg == 3:
        c_pos, n1_pos, n2_pos = coords[0], coords[1], coords[2]
        d1 = float(np.linalg.norm(n1_pos - c_pos))
        d2 = float(np.linalg.norm(n2_pos - c_pos))
        apex, other = (n1_pos, n2_pos) if d1 <= d2 else (n2_pos, n1_pos)
        v1 = c_pos - apex
        v2 = other - apex
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 > 1e-10 and n2 > 1e-10:
            cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
            angle = float(np.degrees(np.arccos(cos_t)))

    loop = np.vstack([coords, coords[0:1]])
    rlegs = tuple(float(np.linalg.norm(loop[i + 1] - loop[i])) for i in range(nleg))

    betas: tuple[float, ...] | None = None
    if nleg >= 3:
        b_list: list[float] = []
        for i in range(nleg):
            v_in = loop[i] - loop[i - 1 if i > 0 else nleg - 1]
            v_out = loop[i + 1] - loop[i]
            n_in = float(np.linalg.norm(v_in))
            n_out = float(np.linalg.norm(v_out))
            if n_in > 1e-10 and n_out > 1e-10:
                cos_b = float(
                    np.clip(float(np.dot(v_in, v_out)) / (n_in * n_out), -1.0, 1.0)
                )
                b_list.append(float(np.degrees(np.arccos(cos_b))))
        if len(b_list) == nleg:
            betas = tuple(b_list)

    return scatterer, angle, rlegs, betas


def _execute_shard_in_process(
    frames: Sequence[Atoms],
    task_specs: Sequence[tuple[int, int, int]],
    phase_pad_map: dict[int, Path],
    shared_phase_key: int | None,
    shard_path: Path,
    grid: np.ndarray,
    cfg: FeffConfig,
    radius: float,
    max_nleg: int,
    s02: float,
    exclude_h: bool,
    cw_threshold: float,
    pw_crit: float,
    store_paths: bool,
    store_thresh: float,
    chunk_tasks: int,
    progress_callback: Callable[[int], None] | None = None,
    progress_queue: Any = None,
) -> Path:
    """Run path enumeration + JAX genfmt + ff2chi for ``task_specs`` into ``shard_path``."""
    from .rehr_albers import compute_paths_genfmt, evaluate_paths_chi

    phases: dict[int, PhaseData] = {
        k: read_phase_pad(p) for k, p in phase_pad_map.items()
    }

    with BatchShardWriter(
        shard_path, k_grid=grid, threshold=store_thresh, config=cfg
    ) as writer:
        step = max(1, int(chunk_tasks))
        for chunk_start in range(0, len(task_specs), step):
            chunk = task_specs[chunk_start : chunk_start + step]

            # 1. Enumerate paths for all tasks in the chunk
            task_slices: list[_TaskSlice] = []
            for fp, f_idx, s_idx in chunk:
                atoms = frames[fp]
                pkey = shared_phase_key if shared_phase_key is not None else s_idx
                phase = phases[pkey]
                groups = enumerate_paths(
                    atoms,
                    s_idx,
                    phase,
                    radius=radius,
                    max_nleg=max_nleg,
                    pw_crit=pw_crit,
                    exclude_hydrogen=exclude_h,
                )
                abs_elem = atoms.get_chemical_symbols()[s_idx]
                task_slices.append(
                    _TaskSlice(
                        frame_idx=f_idx,
                        site_idx=s_idx,
                        absorber_element=abs_elem,
                        phase_key=pkey,
                        groups=groups,
                    )
                )

            # 2. Batch all paths across the chunk by (phase_key, nleg)
            bucketed: dict[tuple[int, int], list[tuple[int, EnumeratedPathGroup]]] = {}
            for t_i, ts in enumerate(task_slices):
                for g in ts.groups:
                    bucketed.setdefault((ts.phase_key, g.nleg), []).append((t_i, g))

            task_chis: list[np.ndarray] = [
                np.zeros_like(grid) for _ in range(len(task_slices))
            ]
            task_paths: list[list[PathResult]] = [[] for _ in range(len(task_slices))]
            task_xportx: list[float] = [0.0 for _ in range(len(task_slices))]

            for pkey, nleg in sorted(bucketed.keys(), key=lambda x: (x[1], x[0])):
                entries = bucketed[(pkey, nleg)]
                phase = phases[pkey]
                ne1 = phase.ne1
                k_native = phase.k_ang[:ne1]

                coords_cat = np.concatenate([g.coords for _, g in entries], axis=0)
                ipots_cat = np.concatenate([g.ipots for _, g in entries], axis=0)
                degs_cat = np.concatenate([g.degeneracies for _, g in entries], axis=0)

                batch = compute_paths_genfmt(
                    phase, coords_cat, ipots_cat, degeneracies=degs_cat
                )
                all_chis = evaluate_paths_chi(phase, batch, degs_cat, grid, s02=s02)

                offset = 0
                for t_i, g in entries:
                    n_p = len(g.degeneracies)
                    sl = slice(offset, offset + n_p)
                    offset += n_p

                    xport_deg = np.abs(batch.xport[sl] * g.degeneracies)
                    if task_xportx[t_i] <= 0.0 and n_p > 0:
                        task_xportx[t_i] = float(xport_deg[0])
                    ref_x = task_xportx[t_i]
                    cw_ratios = (
                        100.0 * xport_deg / ref_x
                        if ref_x > 0.0
                        else np.zeros(n_p, dtype=np.float64)
                    )

                    keep_chi = cw_ratios >= cw_threshold
                    if np.any(keep_chi):
                        task_chis[t_i] += np.sum(all_chis[sl][keep_chi], axis=0)

                    if store_paths:
                        ts = task_slices[t_i]
                        for p_i in range(n_p):
                            if cw_ratios[p_i] < store_thresh:
                                continue
                            g_idx = sl.start + p_i
                            feff_data = np.column_stack(
                                [
                                    phase.real_2phc[:ne1],
                                    batch.mag_feff[g_idx],
                                    batch.pha_feff[g_idx],
                                    phase.red_fact[:ne1],
                                    phase.lam_ang[:ne1],
                                    phase.rep_ang[:ne1],
                                ]
                            )
                            scatterer, angle, rlegs, betas = _path_geometry_meta(
                                g.coords[p_i], g.leg_elements[p_i]
                            )
                            task_paths[t_i].append(
                                PathResult(
                                    frame_idx=ts.frame_idx,
                                    site_idx=ts.site_idx,
                                    r_eff=float(batch.r_eff_ang[g_idx]),
                                    nlegs=nleg,
                                    degeneracy=float(g.degeneracies[p_i]),
                                    scatterer=scatterer,
                                    cw_ratio=float(cw_ratios[p_i]),
                                    k=k_native,
                                    feff_data=feff_data,
                                    sig2=0.0,
                                    angle=angle,
                                    path_index=len(task_paths[t_i]) + 1,
                                    rlegs=rlegs,
                                    betas=betas,
                                    leg_elements=g.leg_elements[p_i],
                                )
                            )

            # 3. Stream chunk results directly into HDF5
            for t_i, ts in enumerate(task_slices):
                writer.add_task_result(
                    frame_idx=ts.frame_idx,
                    site_idx=ts.site_idx,
                    absorber_element=ts.absorber_element,
                    chi=task_chis[t_i],
                    paths=task_paths[t_i] if store_paths else None,
                )

            if progress_callback is not None:
                progress_callback(len(task_slices))
            if progress_queue is not None:
                progress_queue.put(len(task_slices))

    return shard_path


def _worker_entry(payload: dict[str, Any]) -> Path:
    """Top-level picklable worker entry point for multi-process CPU JAX."""
    cpu_core = payload.pop("cpu_core", None)
    if cpu_core is not None and hasattr(os, "sched_setaffinity"):
        # Pin worker to 1 core BEFORE importing jax so XLA sees MaxParallelism=1
        # (prevents 4 x N_cores XLA/Eigen threadpools per worker on Linux).
        os.sched_setaffinity(0, {int(cpu_core)})
    return _execute_shard_in_process(**payload)


def run_jax_md_exafs(
    frames: Sequence[Atoms],
    absorber_indices: Sequence[int],
    phase_pads: Path | str | Mapping[int, Path | str],
    output_h5: Path | str,
    *,
    config: FeffConfig | None = None,
    k_grid: np.ndarray | None = None,
    cw_threshold: float = 4.0,
    pw_crit: float = 0.0,
    store_paths: bool = True,
    store_min_cw_ratio: float | None = None,
    chunk_tasks: int = 32,
    n_workers: int | None = None,
    write_ensemble: bool = True,
    cluster_mode: str = "running_mean",
    frame_indices: Sequence[int] | None = None,
    progress_callback: Callable[[int], None] | None = None,
) -> Path:
    """Run in-memory JAX MD-EXAFS over a trajectory and write directly to HDF5.

    On GPU backends (CUDA/ROCm), runs in-process with large batches. On CPU
    backends with ``n_workers > 1``, fans out across ``n_workers`` dedicated
    processes (each with single-threaded XLA) for near-linear multi-core scaling.
    """
    import importlib.util

    if importlib.util.find_spec("jax") is None:
        raise ImportError(
            "JAX backend requires the optional 'jax' dependency. "
            "Install with: pip install 'md-exafs[jax]'"
        )

    cfg = FeffConfig() if config is None else config
    grid = DEFAULT_K_GRID if k_grid is None else np.asarray(k_grid, dtype=np.float64)
    out_path = Path(output_h5).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    radius = float(cfg.radius)
    max_nleg = int(cfg.nleg) if cfg.nleg is not None else 4
    s02 = float(cfg.s02) if cfg.s02 is not None else 1.0
    exclude_h = bool(cfg.exclude_hydrogen)
    store_thresh = (
        float(store_min_cw_ratio)
        if store_min_cw_ratio is not None
        else (
            float(cfg.store_min_cw_ratio)
            if cfg.store_min_cw_ratio is not None
            else cw_threshold
        )
    )

    if isinstance(phase_pads, Mapping):
        phase_pad_map: dict[int, Path] = {
            int(s): Path(phase_pads[s]).resolve() for s in absorber_indices
        }
        shared_phase_key: int | None = None
    else:
        phase_pad_map = {0: Path(phase_pads).resolve()}
        shared_phase_key = 0

    f_indices = (
        list(range(len(frames))) if frame_indices is None else list(frame_indices)
    )
    if len(f_indices) != len(frames):
        raise ValueError("frame_indices must have the same length as frames")

    task_specs: list[tuple[int, int, int]] = [
        (fp, f_indices[fp], int(s_idx))
        for fp in range(len(frames))
        for s_idx in absorber_indices
    ]

    workers = 1 if n_workers is None else max(1, int(n_workers))
    # Only fan out to multiple OS processes on CPU when writing an ensemble and enough tasks exist
    use_mp = False
    if workers > 1 and write_ensemble and len(task_specs) >= workers * 2:
        import jax

        use_mp = jax.default_backend() == "cpu"

    if not use_mp:
        shard_path = (
            out_path.with_suffix(".jax_tmp_shard.h5") if write_ensemble else out_path
        )
        _execute_shard_in_process(
            frames=frames,
            task_specs=task_specs,
            phase_pad_map=phase_pad_map,
            shared_phase_key=shared_phase_key,
            shard_path=shard_path,
            grid=grid,
            cfg=cfg,
            radius=radius,
            max_nleg=max_nleg,
            s02=s02,
            exclude_h=exclude_h,
            cw_threshold=cw_threshold,
            pw_crit=pw_crit,
            store_paths=store_paths,
            store_thresh=store_thresh,
            chunk_tasks=chunk_tasks,
            progress_callback=progress_callback,
        )
        if write_ensemble:
            try:
                merge_shards(
                    [shard_path],
                    out_path,
                    fourier_params=cfg.fourier_params,
                    radius=radius,
                    cluster_mode=cluster_mode,
                )
            finally:
                if shard_path.exists():
                    shard_path.unlink()
        return out_path

    # Multi-process CPU execution: split tasks across `workers` processes,
    # each writing its own shard, then merge into ensemble_results.h5
    n_active = min(workers, len(task_specs))
    worker_shards: list[Path] = []
    payloads: list[dict[str, Any]] = []
    avail_cores = (
        sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    )

    for w in range(n_active):
        w_specs = task_specs[w::n_active]
        # Remap frame indices locally so each worker only pickles the frames it uses
        used_fps = sorted({fp for fp, _, _ in w_specs})
        fp_remap = {old: new for new, old in enumerate(used_fps)}
        w_frames = [frames[fp] for fp in used_fps]
        w_specs_local = [(fp_remap[fp], f_idx, s_idx) for fp, f_idx, s_idx in w_specs]

        w_shard = out_path.with_suffix(f".jax_w{w:02d}.h5")
        worker_shards.append(w_shard)
        payloads.append(
            {
                "cpu_core": avail_cores[w % len(avail_cores)] if avail_cores else None,
                "frames": w_frames,
                "task_specs": w_specs_local,
                "phase_pad_map": phase_pad_map,
                "shared_phase_key": shared_phase_key,
                "shard_path": w_shard,
                "grid": grid,
                "cfg": cfg,
                "radius": radius,
                "max_nleg": max_nleg,
                "s02": s02,
                "exclude_h": exclude_h,
                "cw_threshold": cw_threshold,
                "pw_crit": pw_crit,
                "store_paths": store_paths,
                "store_thresh": store_thresh,
                "chunk_tasks": chunk_tasks,
            }
        )

    # Set single-thread env vars in parent BEFORE spawning so children inherit them
    # prior to importing numpy/OpenBLAS/XLA (preventing N_workers x N_cores thread explosion).
    _thread_env = {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false",
    }
    prev_env = {k: os.environ.get(k) for k in _thread_env}
    os.environ.update(_thread_env)
    try:
        # Must use 'spawn' (not Linux default 'fork'): JAX/XLA C++ threadpools are
        # already initialized in the parent after jax.default_backend(), so forking
        # deadlocks workers on Linux.
        ctx = multiprocessing.get_context("spawn")
        if progress_callback is not None:
            with ctx.Manager() as manager:
                pq = manager.Queue()
                for pl in payloads:
                    pl["progress_queue"] = pq
                with ProcessPoolExecutor(max_workers=n_active, mp_context=ctx) as ex:
                    futs = [ex.submit(_worker_entry, pl) for pl in payloads]
                    while any(not f.done() for f in futs):
                        try:
                            n_done = pq.get(timeout=0.2)
                            progress_callback(int(n_done))
                        except queue.Empty:
                            continue
                    # Drain any remaining progress updates
                    while True:
                        try:
                            progress_callback(int(pq.get_nowait()))
                        except queue.Empty:
                            break
                    for f in futs:
                        f.result()
        else:
            with ProcessPoolExecutor(max_workers=n_active, mp_context=ctx) as ex:
                list(ex.map(_worker_entry, payloads))
        merge_shards(
            worker_shards,
            out_path,
            fourier_params=cfg.fourier_params,
            radius=radius,
            cluster_mode=cluster_mode,
        )
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        for s_path in worker_shards:
            if s_path.exists():
                s_path.unlink()

    return out_path
