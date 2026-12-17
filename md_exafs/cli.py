#!/usr/bin/env python3
"""Streamlined CLI interface for Larch Wrapper - EXAFS processing pipeline."""

from enum import Enum
from pathlib import Path
from typing import Any

import typer
from ase import Atoms
from ase.io import read as ase_read
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
)

from md_exafs.stop import RunStoppedError, install_sigterm_handler

from . import DEFAULT_CACHE_DIR
from .exafs_data import (
    EXAFSDataCollection,
    PlotConfig,
    plot_exafs_matplotlib,
)
from .feff_utils import (
    PRESETS,
    FeffConfig,
    WindowType,
)
from .pipeline import (
    FeffBatch,
    FeffExecutor,
    FeffTask,
    PipelineProcessor,
    ResultProcessor,
)


class PlotComponent(str, Enum):
    """Available plot components."""

    INDIVIDUAL = "individual"
    AVERAGE = "average"
    FRAMES = "frames"
    SITES = "sites"
    PATHS = "paths"
    ALL = "all"


def parse_plot_components(components_str: str) -> list[PlotComponent]:
    """Parse comma-separated plot components string."""
    if not components_str:
        return [PlotComponent.ALL]

    components = []
    for comp in components_str.split(","):
        comp = comp.strip().lower()
        try:
            components.append(PlotComponent(comp))
        except ValueError:
            available = ", ".join([c.value for c in PlotComponent])
            raise typer.BadParameter(
                f"Invalid plot component '{comp}'. Available: {available}"
            ) from None
    # If 'all' is specified, expand to standard components while preserving explicit 'paths'
    if PlotComponent.ALL in components:
        expanded = [
            PlotComponent.INDIVIDUAL,
            PlotComponent.AVERAGE,
            PlotComponent.FRAMES,
            PlotComponent.SITES,
        ]
        if PlotComponent.PATHS in components:
            expanded.append(PlotComponent.PATHS)
        return expanded
    return list(dict.fromkeys(components))


def _load_experimental_overlay(
    experimental: Path,
    experimental_kwargs: str | None,
    fourier_params: dict,
    s02: float,
    e0_shift: float,
    overall_group: Any | None,
    console: Console,
) -> tuple[dict[str, Any] | None, Any | None]:
    """Load an experimental spectrum for plotting and adjust a copy of the simulation.

    Per ADR 0009, the experimental spectrum is never scaled or shifted;
    ``s02`` and ``e0_shift`` are applied only to a copy of the simulated
    overall average for visual comparison.
    """
    import copy
    import json

    import numpy as np

    from .experimental import read_experimental_spectrum, scaled_chi_arrays
    from .spectra import resample_chi, xftf_arrays

    source: object = experimental
    if experimental_kwargs:
        try:
            extra = json.loads(experimental_kwargs)
        except json.JSONDecodeError as exc:
            raise typer.BadParameter(
                f"Invalid JSON in --experimental-kwargs: {exc}"
            ) from exc
        if not isinstance(extra, dict):
            raise typer.BadParameter("--experimental-kwargs must be a JSON object")
        source = {"path": str(experimental), **extra}

    console.print(
        f"\n[cyan]Loading experimental spectrum from {experimental}...[/cyan]"
    )
    ft_clean = {
        k: (v.value if hasattr(v, "value") else v) for k, v in fourier_params.items()
    }
    try:
        k_exp, chi_exp, _exp_meta = read_experimental_spectrum(source)
        # Resample onto a uniform k grid (0.05 A^-1) before xftf, as non-uniform
        # experimental grids with fine spacing can overflow Larch's nfft=2048 buffer.
        k_exp_grid = np.arange(
            max(0.05, float(np.nanmin(k_exp))),
            float(np.nanmax(k_exp)) + 1e-9,
            0.05,
        )
        chi_exp_grid = resample_chi(k_exp, chi_exp, k_exp_grid)
        ft_exp = xftf_arrays(k_exp_grid, chi_exp_grid, ft_clean, warn_uncovered=False)
        exp_dict = {
            "k": k_exp_grid,
            "chi": chi_exp_grid,
            "r": ft_exp["r"],
            "chir_mag": ft_exp["chir_mag"],
        }
        adjusted_overall = overall_group
        if overall_group is not None and (s02 != 1.0 or e0_shift != 0.0):
            adjusted_overall = copy.deepcopy(overall_group)
            k_sim, chi_sim = scaled_chi_arrays(
                adjusted_overall.k, adjusted_overall.chi, s02=s02, e0_shift=e0_shift
            )
            chi_sim_u = resample_chi(k_sim, chi_sim, adjusted_overall.k)
            ft_sim = xftf_arrays(
                adjusted_overall.k, chi_sim_u, ft_clean, warn_uncovered=False
            )
            adjusted_overall.chi = chi_sim_u
            adjusted_overall.r = ft_sim["r"]
            adjusted_overall.chir_mag = ft_sim["chir_mag"]
            adjusted_overall.chir_re = ft_sim["chir_re"]
            adjusted_overall.chir_im = ft_sim["chir_im"]
        console.print(
            f"[green]✓ Experimental spectrum loaded: {len(k_exp)} points "
            f"(simulation overlay S02={s02}, ΔE0={e0_shift} eV)[/green]"
        )
        return exp_dict, adjusted_overall
    except Exception as exp_err:
        console.print(
            f"[yellow]Warning: Could not process experimental spectrum: {exp_err}[/yellow]"
        )
        return None, overall_group


def _diagnose_missing_paths(hdf5_path: "Path", output_dir: "Path", console) -> None:
    """Print diagnostic information when path contributions are unexpectedly empty."""
    import h5py

    lines = ["[yellow]Warning: No path contributions found in HDF5.[/yellow]"]

    try:
        with h5py.File(hdf5_path, "r", locking=False) as h5:
            frames_grp = h5.get("frames")
            if frames_grp is None:
                lines.append("  [dim]HDF5 has no frames group at all.[/dim]")
            else:
                n_frames = len(frames_grp)
                n_sites_total = 0
                n_sites_with_paths = 0
                n_sites_without_paths = 0
                for frame_name in frames_grp:
                    sites_grp = frames_grp[frame_name].get("sites")
                    if sites_grp is None:
                        continue
                    for site_name in sites_grp:
                        n_sites_total += 1
                        if "paths" in sites_grp[site_name]:
                            n_sites_with_paths += 1
                        else:
                            n_sites_without_paths += 1

                lines.append(
                    f"  [dim]HDF5 has {n_frames} frames, "
                    f"{n_sites_total} sites total, "
                    f"{n_sites_with_paths} with paths stored.[/dim]"
                )
                if n_sites_with_paths == 0 and n_sites_total > 0:
                    lines.append(
                        "  [yellow]Hint: paths were not written to HDF5. "
                        "Possible causes:[/yellow]"
                    )
    except Exception:  # noqa: BLE001, S110
        pass

    # Look for feffNNNN.dat files on disk
    try:
        from .feff_utils import get_feff_numbered_files

        feff_dat_dirs = []
        for site_dir in output_dir.glob("frame_*/site_*"):
            if get_feff_numbered_files(site_dir):
                feff_dat_dirs.append(site_dir)
        if feff_dat_dirs:
            lines.append(
                f"  [dim]Found feffNNNN.dat files in {len(feff_dat_dirs)} "
                "site dir(s) on disk — path files exist but parsing failed.[/dim]"
            )
            lines.append(
                "  [yellow]Try running with --log-level debug to see "
                "FeffPathGroup errors.[/yellow]"
            )
        else:
            lines.append(
                "  [dim]No feffNNNN.dat files found on disk in output tree.[/dim]"
            )
            lines.append(
                "  [yellow]Possible causes:[/yellow]\n"
                "    • FEFF ran with CONTROL 0 0 0 … 0 0 (paths/genfmt disabled)\n"
                "    • Used --reuse-potentials and FEFF crashed before generating"
                " paths\n"
                "    • Files were cleaned up before path reading"
            )
    except Exception:  # noqa: BLE001, S110
        pass

    for line in lines:
        console.print(line)


app = typer.Typer(
    name="md-exafs",
    help="CLI for ensemble-averaged EXAFS spectroscopy from MD trajectories",
    invoke_without_command=True,
    no_args_is_help=True,
)
console = Console()


def create_progress() -> Progress:
    """Create progress bar for processing tasks."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        console=console,
    )


def load_config(
    config_file: Path | None = None, preset: str | None = None
) -> FeffConfig:
    """Load configuration from file or preset."""
    if config_file:
        config = FeffConfig.from_yaml(config_file)
        console.print(f"[dim]Loaded configuration from {config_file}[/dim]")
    elif preset:
        config = FeffConfig.from_preset(preset)
        console.print(f"[dim]Using '{preset}' preset[/dim]")
    else:
        config = FeffConfig()
        console.print("[dim]Using default configuration[/dim]")
    return config


def load_cli_defaults(config_file: Path | None) -> dict:
    """Return the ``cli:`` section from a YAML config file as a flat dict.

    The ``cli:`` section lets users encode pipeline flag defaults that are
    normally CLI-only (e.g. ``all_frames``, ``hdf5``, ``plot_include``) so
    they don't have to be repeated on every invocation.  Explicit CLI flags
    always override these values.
    """
    if config_file is None:
        return {}
    try:
        import yaml

        with open(config_file) as f:
            raw = yaml.safe_load(f)
        if isinstance(raw, dict):
            return dict(raw.get("cli", {}) or {})
    except Exception:  # noqa: BLE001, S110
        pass
    return {}


def _resolve_cli_arg(cli_value, yaml_value, default):
    """Return the first non-None value.

    Priority: explicit CLI arg > YAML cli: default > hardcoded default.
    """
    if cli_value is not None:
        return cli_value
    if yaml_value is not None:
        return yaml_value
    return default


def _get_cli_default(cli_defaults: dict, key: str):
    """Get a CLI default value from YAML, accepting snake_case and kebab-case.

    This makes config files resilient to either style, e.g. ``reuse_potentials``
    and ``reuse-potentials``.
    """
    if key in cli_defaults:
        return cli_defaults[key]
    kebab_key = key.replace("_", "-")
    if kebab_key in cli_defaults:
        return cli_defaults[kebab_key]
    return None


def update_config_from_cli_options(
    config: FeffConfig,
    # FEFF Input parameters
    radius: float | None = None,
    edge: str | None = None,
    # Analysis parameters
    kmin: float | None = None,
    kmax: float | None = None,
    kweight: int | None = None,
    dk: float | None = None,
    dk2: float | None = None,
    window: str | None = None,
    rmax_out: float | None = None,
    with_phase: bool | None = None,
    nfft: int | None = None,
    kstep: float | None = None,
    # Processing parameters
    parallel: bool | None = None,
    workers: int | None = None,
    force_recalculate: bool | None = None,
    cleanup: bool | None = None,
    clean_scratch: bool | None = None,
) -> FeffConfig:
    """Update configuration with CLI options (only non-None values)."""
    from dataclasses import replace

    # Build update dictionary with only non-None values
    updates = {}

    # FEFF Input parameters
    if radius is not None:
        updates["radius"] = radius
    if edge is not None:
        updates["edge"] = edge

    # Analysis parameters
    if kmin is not None:
        updates["kmin"] = kmin
    if kmax is not None:
        updates["kmax"] = kmax
    if kweight is not None:
        updates["kweight"] = kweight
    if dk is not None:
        updates["dk"] = dk
    if dk2 is not None:
        updates["dk2"] = dk2
    if window is not None:
        updates["window"] = WindowType(window)
    if rmax_out is not None:
        updates["rmax_out"] = rmax_out
    if with_phase is not None:
        updates["with_phase"] = with_phase
    if nfft is not None:
        updates["nfft"] = nfft
    if kstep is not None:
        updates["kstep"] = kstep

    # Processing parameters
    if parallel is not None:
        updates["parallel"] = parallel
    if workers is not None:
        updates["n_workers"] = workers
    if force_recalculate is not None:
        updates["force_recalculate"] = force_recalculate
    if cleanup is not None:
        updates["cleanup_feff_files"] = cleanup
    if clean_scratch is not None:
        updates["clean_scratch"] = clean_scratch

    # Apply updates
    if updates:
        config = replace(config, **updates)
        console.print(f"[dim]Updated config with {len(updates)} CLI parameters[/dim]")

    return config


def parse_absorber_specification(absorber: str, atoms, all_sites: bool = False) -> dict:
    """Parse absorber specification into normalized form.

    Args:
        absorber: Either element symbol (e.g., 'Fe') or comma-separated indices
                 (e.g., '0,1,2') or combined (e.g., 'Fe:0,1') for specific element sites
        atoms: ASE Atoms object
        all_sites: If True and absorber is element symbol, use all matching sites

    Returns:
        Dict with 'absorber' (list of indices), 'element' (element symbol),
        and 'description' (for display)

    Note:
        Combined format 'Element:idx1,idx2' uses relative indexing within element sites.
        E.g., 'Fe:0,1' means the 1st and 2nd Fe sites, not absolute indices 0,1.
    """
    # Check if absorber looks like indices (contains digits and commas)
    elements = atoms.get_chemical_symbols()
    if absorber.replace(",", "").replace(" ", "").isdigit():
        # Parse as comma-separated indices
        indices = [int(x.strip()) for x in absorber.split(",")]

        # Validate indices
        max_index = len(atoms) - 1
        invalid_indices = [i for i in indices if i < 0 or i > max_index]
        if invalid_indices:
            raise ValueError(
                f"Invalid atom indices {invalid_indices}. "
                f"Must be between 0 and {max_index}"
            )

        # Get element symbols for selected indices only
        selected_elements = [elements[i] for i in indices]
        unique_elements = list(set(selected_elements))

        if len(unique_elements) == 1:
            description = f"indices {indices} ({unique_elements[0]})"
        else:
            raise ValueError(
                f"Multiple species selected: {unique_elements}. "
                "We only support running FEFF on a single element.\n"
                "If you want to choose based on the indices of a specific element, "
                " use 'Element:idx1,idx2' or use the element symbol "
                "(with the optional --all-sites flag)."
            )

        return {
            "absorber": indices,
            "element": unique_elements[0],
            "description": description,
        }
    elif ":" in absorber:
        # Parse as combined element and indices, e.g. 'Fe:0,1'
        try:
            element_part, indices_part = absorber.split(":")
            element = element_part.strip()
            chosen_indices = [int(x.strip()) for x in indices_part.split(",")]

            # Find all indices of atoms with this element
            all_element_indices = [
                i for i, atom in enumerate(atoms) if atom.symbol == element
            ]

            if not all_element_indices:
                raise ValueError(f"No atoms with symbol '{element}' found in structure")

            # Now we want the actual indices in the full atoms list
            indices = []
            for idx in chosen_indices:
                if idx < 0 or idx >= len(all_element_indices):
                    raise ValueError(
                        f"Invalid index {idx} for element '{element}'. "
                        f"Must be between 0 and {len(all_element_indices) - 1}"
                    )
                indices.append(all_element_indices[idx])

            description = f"element {element} (indices {indices})"
            return {"absorber": indices, "element": element, "description": description}
        except ValueError as e:
            raise ValueError(
                f"Invalid absorber format '{absorber}'. "
                f"Use 'Element:idx1,idx2' or 'idx1,idx2' or 'Element'. "
                "Note that multiple elements are not supported in a single run."
            ) from e

    else:
        # Parse as element symbol
        element = absorber.strip()

        # Find all matching indices
        matching_indices = [i for i, atom in enumerate(atoms) if atom.symbol == element]

        if not matching_indices:
            raise ValueError(f"No atoms with symbol '{element}' found in structure")

        if all_sites:
            selected_indices = matching_indices
            description = (
                f"element {element} (all {len(selected_indices)} sites: "
                f"{selected_indices})"
            )
        else:
            # Default: use first site but inform user about others
            selected_indices = [matching_indices[0]]  # Keep as list for consistency
            description = (
                f"element {element} (site {matching_indices[0]}, "
                f"{len(matching_indices) - 1} other sites available)"
            )
            if len(matching_indices) > 1:
                console.print(
                    f"[yellow]Note: Found {len(matching_indices)} {element} sites. "
                    f"Using first site ({matching_indices[0]}). "
                    f"Use --all-sites to process all sites: {matching_indices}[/yellow]"
                )

        return {
            "absorber": selected_indices,
            "element": element,
            "description": description,
        }


@app.command("info")
def show_info() -> None:
    """Show system and dependency information."""
    # Create processor with default cache to show diagnostics
    processor = PipelineProcessor(
        config=FeffConfig(),
        cache_dir=DEFAULT_CACHE_DIR,
    )
    diagnostics = processor.get_diagnostics()

    console.print("[bold cyan]EXAFS Processing System Info[/bold cyan]")
    console.print(f"Python version: {diagnostics['python_version']}")
    console.print(f"Platform: {diagnostics['platform']}")
    console.print(f"Cache enabled: {diagnostics['cache_enabled']}")

    if diagnostics["cache_enabled"]:
        console.print(f"Cache directory: {diagnostics['cache_dir']}")
        console.print(f"Cache files: {diagnostics['cache_files']}")
        console.print(f"Cache size: {diagnostics['cache_size_mb']:.2f} MB")


@app.command("generate")
def generate_feff_inputs(
    structure: Path = typer.Argument(..., help="Path to structure file"),
    absorber: str = typer.Argument(
        ...,
        help="Absorbing atom symbol, site indices, or combined "
        "(e.g., 'Fe', '0,1,2', or 'Fe:0,1')",
    ),
    output_dir: Path = typer.Option(
        Path("feff_inputs"), "--output", "-o", help="Output directory"
    ),
    config_file: Path | None = typer.Option(
        None, "--config", "-c", help="YAML configuration file"
    ),
    preset: str | None = typer.Option(
        None, "--preset", "-p", help=f"Configuration preset: {list(PRESETS.keys())}"
    ),
    all_frames: bool = typer.Option(
        False,
        "--all-frames",
        "--trajectory",
        "-t",
        help="Generate inputs for all frames in trajectory",
    ),
    all_sites: bool = typer.Option(
        False, "--all-sites", help="Generate inputs for all sites of the given element"
    ),
    cleanup: bool = typer.Option(
        True, "--cleanup/--no-cleanup", help="Clean up unnecessary files"
    ),
    # FEFF Input Parameters
    radius: float | None = typer.Option(
        None, "--radius", help="Cluster radius in Angstroms"
    ),
    edge: str | None = typer.Option(
        None, "--edge", help="Absorption edge (K, L1, L2, L3)"
    ),
    ase_read_kwargs: str | None = typer.Option(
        None,
        "--ase-kwargs",
        help=(
            "JSON string of ASE read kwargs. Examples: "
            '\'{"index":":"}\' (all frames), '
            '\'{"index":"::10"}\' (every 10th frame), '
            '\'{"format":"vasp"}\' (force format).'
            "NOTE: frame labels in output directories and HDF5 "
            "(frame_0000, frame_0001, ...) are the 0-based "
            "processing order, not original trajectory indices. "
            'With --ase-kwargs {"index":"0::50"}: '
            "frame_0000 -> traj frame 0, frame_0001 -> traj frame 50, etc."
        ),
    ),
) -> None:
    """Generate FEFF input files for structure.

    The absorber can be specified as:
    - Element symbol (e.g., 'Fe') - uses first site by default
    - Comma-separated indices (e.g., '0,1,2') - uses specific sites
    - Combined format (e.g., 'Fe:0,1') - specific sites of given element

    Use --all-frames with element symbol to process all frames in trajectory.
    Use --all-sites with element symbol to process all matching sites.

    Use --ase-kwargs to pass additional arguments to ase.io.read():
    - '{"index": ":"}' to read all frames
    - '{"index": "0:10"}' to read first 10 frames
    - '{"index": "::10"}' Every 10th frame
    - Other ASE read kwargs like format, parallel, etc.
    """
    if not structure.exists():
        console.print(f"[red]Error: Structure file {structure} not found[/red]")
        raise typer.Exit(1)

    try:
        config = load_config(config_file, preset)
        config = update_config_from_cli_options(
            config,
            radius=radius,
            edge=edge,
            cleanup=cleanup,
        )

        # Parse ASE read kwargs if provided
        read_kwargs = {"index": ":"} if all_frames else {"index": -1}
        if ase_read_kwargs:
            import json

            try:
                read_kwargs = json.loads(ase_read_kwargs)
                console.print(f"[dim]Using ASE read kwargs: {read_kwargs}[/dim]")
            except json.JSONDecodeError as e:
                console.print(f"[red]Error: Invalid JSON in --ase-kwargs: {e}[/red]")
                raise typer.Exit(1) from e

        # Load structures based on trajectory flag and kwargs
        structures = ase_read(str(structure), **read_kwargs)
        if not isinstance(structures, list):
            structures = [structures]
        console.print(f"[dim]Loaded {len(structures)} frames from file[/dim]")

        # Resolve output_dir to absolute path immediately
        # to avoid issues with CWD changes
        output_dir = output_dir.resolve()

        # Parse absorber specification using first structure as reference
        # Note this assumes that the indices are valid for all frames!
        absorber_spec = parse_absorber_specification(absorber, structures[0], all_sites)

        console.print(
            f"[cyan]Generating FEFF inputs for {absorber_spec['description']}...[/cyan]"
        )

        # Use default cache directory for consistency
        processor = PipelineProcessor(
            config=config,
            cache_dir=DEFAULT_CACHE_DIR,
        )

        if all_frames and len(structures) > 1:
            # Generate inputs for all frames (trajectory mode)
            console.print(
                f"[cyan]Processing trajectory: {len(structures)} frames × "
                f"{len(absorber_spec['absorber'])} sites...[/cyan]"
            )

            batch = processor.input_generator.generate_trajectory_inputs(
                structures=structures,
                absorber=absorber_spec["absorber"],
                output_dir=output_dir,
            )
        else:
            # Generate inputs for single structure (or single frame with multiple sites)
            batch = processor.input_generator.generate_single_site_inputs(
                structure=structures[0],
                absorber=absorber_spec["absorber"],
                output_dir=output_dir,
            )

        console.print(f"[green]✓ Generated {len(batch.tasks)} FEFF input files[/green]")

        # Determine structure from tasks
        if batch.tasks:
            # Count unique frames and sites
            frames_by_index = batch.get_tasks_by_frame()
            num_frames = len(frames_by_index)
            num_sites = (
                len(batch.tasks) // num_frames if num_frames > 0 else len(batch.tasks)
            )

            console.print(f"  Output directory: {output_dir}")

            if num_frames > 1:
                console.print(f"  {num_frames} frames × {num_sites} sites")
            else:
                console.print(f"  {num_sites} sites")

            # Show example directories (full frame_XXXX/site_XXXX paths)
            example_dirs = [
                f"{task.feff_dir.parent.name}/{task.feff_dir.name}"
                for task in batch.tasks[: min(5, len(batch.tasks))]
            ]
            if example_dirs:
                console.print(f"  Examples: {', '.join(example_dirs)}")
            if len(batch.tasks) > 5:
                console.print(f"  ... and {len(batch.tasks) - 5} more")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1) from e


@app.command("run-feff")
def run_feff(
    directories: list[Path] = typer.Argument(
        ..., help="Directories containing feff.inp files"
    ),
    parallel: bool = typer.Option(
        True, "--parallel/--sequential", help="Run FEFF calculations in parallel"
    ),
    workers: int | None = typer.Option(
        None, "--workers", "-w", help="Number of parallel workers"
    ),
    cleanup: bool = typer.Option(
        True, "--cleanup/--no-cleanup", help="Clean up unnecessary files"
    ),
    cache_dir: Path | None = typer.Option(
        None, "--cache-dir", help="Cache directory for FEFF results"
    ),
    force_recalculate: bool = typer.Option(
        False,
        "--force/--no-force",
        help="Force recalculation even if cached results exist",
    ),
) -> None:
    """Run FEFF calculations in specified directories."""
    # Validate directories and create FeffTask objects

    valid_tasks = []
    for feff_dir in directories:
        # Convert to absolute path to avoid working directory issues
        feff_dir = feff_dir.resolve()

        if not feff_dir.exists():
            console.print(
                f"[yellow]Warning: Directory {feff_dir} not found, skipping[/yellow]"
            )
            continue

        feff_inp = feff_dir / "feff.inp"
        if not feff_inp.exists():
            console.print(
                f"[yellow]Warning: No feff.inp in {feff_dir}, skipping[/yellow]"
            )
            continue

        # Create FeffTask from directory
        # Extract frame/site indices from directory name if possible
        frame_index = 0
        site_index = 0

        # Try to parse frame_XXXX/site_XXXX pattern
        parts = feff_dir.parts
        for _i, part in enumerate(parts):
            if part.startswith("frame_") and part[6:].isdigit():
                frame_index = int(part[6:])
            if part.startswith("site_") and part[5:].isdigit():
                site_index = int(part[5:])

        task = FeffTask(
            input_file=feff_inp,
            site_index=site_index,
            frame_index=frame_index,
        )
        valid_tasks.append(task)

    if not valid_tasks:
        console.print("[red]Error: No valid FEFF directories found[/red]")
        raise typer.Exit(1)

    try:
        config = FeffConfig(cleanup_feff_files=cleanup)

        console.print(
            f"[cyan]Running FEFF calculations in "
            f"{len(valid_tasks)} directories...[/cyan]"
        )

        # Use default cache directory if not specified
        if cache_dir is None:
            cache_dir = DEFAULT_CACHE_DIR

        # Create batch and execute using PipelineProcessor with caching
        # Use first task's parent directory as output_dir for batch
        output_dir = valid_tasks[0].feff_dir.parent if valid_tasks else Path(".")
        batch = FeffBatch(tasks=valid_tasks, output_dir=output_dir, config=config)
        executor = FeffExecutor(
            max_workers=workers,
            cache_dir=cache_dir,
            force_recalculate=force_recalculate,
        )

        with create_progress() as progress:
            task_id = progress.add_task("Running FEFF...", total=len(valid_tasks))

            # Execute all FEFF calculations
            task_results = executor.execute_batch(batch, parallel=parallel)

            progress.update(
                task_id,
                completed=len(valid_tasks),
                description="[green]✓ Complete![/green]",
            )

        # Count successes
        success_count = sum(1 for success in task_results.values() if success)
        failed_tasks = [
            task_id for task_id, success in task_results.items() if not success
        ]

        console.print(
            f"[green]✓ FEFF calculations completed: "
            f"{success_count}/{len(valid_tasks)} successful[/green]"
        )

        if failed_tasks:
            console.print(f"[yellow]Failed tasks: {failed_tasks[:5]}")
            if len(failed_tasks) > 5:
                console.print(f"  ... and {len(failed_tasks) - 5} more")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1) from e


@app.command("analyze")
def analyze_feff_outputs(
    inputs: list[Path] = typer.Argument(
        None,
        help=(
            "Either a single HDF5 results file (results.h5) or one or more "
            "directories containing FEFF chi.dat output files."
        ),
    ),
    output_dir: Path = typer.Option(
        Path("analysis"), "--output", "-o", help="Output directory for plots"
    ),
    config_file: Path | None = typer.Option(
        None, "--config", "-c", help="YAML configuration file"
    ),
    preset: str | None = typer.Option(
        None, "--preset", "-p", help=f"Configuration preset: {list(PRESETS.keys())}"
    ),
    show_plot: bool = typer.Option(False, "--show", help="Display plots interactively"),
    plot_style: str = typer.Option(
        "publication",
        "--style",
        help=(
            "Plot style: 'publication', 'presentation', "
            "or path to matplotlib style file"
        ),
    ),
    save_groups: bool = typer.Option(
        False,
        "--save-groups",
        help="Save averaged Larch Groups to files (ASCII format)",
    ),
    plot_include: str = typer.Option(
        "all",
        "--plot-include",
        help=(
            "Comma-separated list of plot components to include. "
            "Options: 'individual', 'average', 'frames', 'sites', 'paths', 'all'. "
            "'paths' requires an HDF5 input with stored path contributions. "
            "Examples: 'average', 'average,paths', 'average,frames,paths'"
        ),
    ),
    max_paths: int | None = typer.Option(
        None,
        "--max-paths",
        help=(
            "Maximum number of path contributions to display in paths panel"
            " (ranked by amplitude)."
        ),
    ),
    min_cw_ratio: float | None = typer.Option(
        None,
        "--min-cw-ratio",
        help=(
            "Minimum curved-wave amplitude ratio (0-100) relative to the strongest"
            " path. Paths below this threshold are excluded before display."
            " E.g. 5.0 keeps paths with >=5% of the peak amplitude."
        ),
    ),
    absorber: str | None = typer.Option(
        None,
        "--absorber",
        help="Absorber element symbol for plot labelling (e.g. 'Cu').",
    ),
    edge: str | None = typer.Option(
        None,
        "--edge",
        help="Absorption edge for plot labelling (e.g. 'K').",
    ),
    # Analysis Parameters
    kmin: float | None = typer.Option(
        None, "--kmin", help="Starting k for Fourier transform (Å⁻¹)"
    ),
    kmax: float | None = typer.Option(
        None, "--kmax", help="Ending k for Fourier transform (Å⁻¹)"
    ),
    kweight: int | None = typer.Option(
        None, "--kweight", help="k-weighting exponent (1, 2, or 3)"
    ),
    dk: float | None = typer.Option(
        None, "--dk", help="Tapering parameter for FT window"
    ),
    dk2: float | None = typer.Option(
        None, "--dk2", help="Second tapering parameter for FT window"
    ),
    window: str | None = typer.Option(
        None, "--window", help=f"Window function: {[w.value for w in WindowType]}"
    ),
    rmax_out: float | None = typer.Option(
        None, "--rmax-out", help="Highest R for output data (Å)"
    ),
    with_phase: bool | None = typer.Option(
        None, "--with-phase/--no-phase", help="Output phase as well as magnitude"
    ),
    nfft: int | None = typer.Option(None, "--nfft", help="Number of FFT points"),
    kstep: float | None = typer.Option(None, "--kstep", help="k-step for FFT (Å⁻¹)"),
    experimental: Path | None = typer.Option(
        None,
        "--experimental",
        "-e",
        help="Optional experimental spectrum file (.prj, .dat, .chi) to overlay",
    ),
    experimental_kwargs: str | None = typer.Option(
        None,
        "--experimental-kwargs",
        help=(
            "JSON object of reader options forwarded to read_experimental_spectrum, "
            'e.g. \'{"labels": "chi,k"}\' or \'{"group": "Cu_foil"}\''
        ),
    ),
    e0_shift: float = typer.Option(
        0.0,
        "--e0-shift",
        help="Photoelectron threshold energy shift ΔE0 in eV for experimental alignment",
    ),
    s02: float = typer.Option(
        1.0,
        "--s02",
        help="Amplitude reduction factor S02 for experimental alignment",
    ),
) -> None:
    """Analyze EXAFS data and generate plots.

    Accepts either an HDF5 results file (from ``larch-cli pipeline --hdf5``) or
    one or more directories containing FEFF chi.dat output files.

    HDF5 mode (recommended):
      larch-cli analyze results.h5 --plot-include average,paths
      larch-cli analyze results.h5 --kmax 14 --dk 2 --plot-include average,paths --show

    All FFT parameters (--kmin, --kmax, --dk, etc.) are applied fresh each time,
    so you can tweak and re-run without re-running FEFF calculations.

    Directory mode (legacy):
      larch-cli analyze pipeline_output/frame_*/site_* --plot-include average

    Plot components:
    - 'individual': Individual per-site spectra
    - 'average': Overall average (all sites and frames)
    - 'frames': Per-frame averages
    - 'sites': Per-site averages
    - 'paths': Path contributions panel (HDF5 mode only)
    - 'all': All components except 'paths' (opt-in)
    """
    if not inputs:
        console.print(
            "[red]Error: provide an HDF5 file or FEFF output directories[/red]"
        )
        raise typer.Exit(1)

    # ── Detect input mode ────────────────────────────────────────────────────
    hdf5_mode = len(inputs) == 1 and inputs[0].suffix.lower() in (".h5", ".hdf5")
    hdf5_path: Path | None = inputs[0] if hdf5_mode else None

    try:
        config = load_config(config_file, preset)
        config = update_config_from_cli_options(
            config,
            kmin=kmin,
            kmax=kmax,
            kweight=kweight,
            dk=dk,
            dk2=dk2,
            window=window,
            rmax_out=rmax_out,
            with_phase=with_phase,
            nfft=nfft,
            kstep=kstep,
        )

        output_dir = output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        plot_components = parse_plot_components(plot_include)
        want_paths = PlotComponent.PATHS in plot_components
        max_paths_val = max_paths

        # ── HDF5 mode ────────────────────────────────────────────────────────
        if hdf5_mode:
            if not hdf5_path.exists():
                console.print(f"[red]Error: HDF5 file not found: {hdf5_path}[/red]")
                raise typer.Exit(1)

            console.print(f"[cyan]Loading EXAFS data from {hdf5_path}...[/cyan]")

            from .pipeline import load_results_from_hdf5

            # Shared with the marimo notebook's "analyse an existing HDF5"
            # entry point so the two cannot drift apart.
            try:
                loaded = load_results_from_hdf5(
                    hdf5_path,
                    config,
                    want_paths=want_paths,
                    min_cw_ratio=min_cw_ratio,
                    output_dir=output_dir,
                )
            except ValueError as exc:
                console.print(
                    f"[red]Error: {exc} Was the pipeline run with --hdf5?[/red]"
                )
                raise typer.Exit(1) from exc

            groups = loaded.groups
            frame_averages = loaded.frame_averages
            site_averages = loaded.site_averages
            overall_average = loaded.overall_average
            path_contributions = loaded.path_contributions

            console.print(f"[dim]Loaded {len(groups)} site spectra from HDF5[/dim]")
            if path_contributions:
                console.print(
                    f"[dim]Path contributions: {len(path_contributions)}"
                    " unique paths[/dim]"
                )
            elif want_paths:
                console.print(
                    "[yellow]Warning: No path contributions found in HDF5. "
                    "Re-run pipeline with --keep-paths to store them.[/yellow]"
                )

            # Absorber/edge for plot labels (from HDF5 metadata if not overridden)
            plot_absorber = absorber or ""
            plot_edge = edge or config.edge
            if not plot_absorber and groups:
                plot_absorber = next(iter(groups.values())).absorber_element or "X"

        # ── Directory mode (legacy) ───────────────────────────────────────────
        else:
            if want_paths:
                console.print(
                    "[yellow]Warning: 'paths' component requires HDF5 input; "
                    "ignoring for directory mode.[/yellow]"
                )
                plot_components = [
                    c for c in plot_components if c != PlotComponent.PATHS
                ]
                want_paths = False

            valid_tasks: list[FeffTask] = []
            for feff_dir in inputs:
                if not feff_dir.exists():
                    console.print(
                        f"[yellow]Warning: {feff_dir} not found, skipping[/yellow]"
                    )
                    continue
                if not (feff_dir / "chi.dat").exists():
                    console.print(
                        f"[yellow]Warning: No chi.dat in {feff_dir}, skipping[/yellow]"
                    )
                    continue

                frame_index = 0
                site_index = 0
                for part in feff_dir.parts:
                    if part.startswith("frame_") and part[6:].isdigit():
                        frame_index = int(part[6:])
                    if part.startswith("site_") and part[5:].isdigit():
                        site_index = int(part[5:])

                input_file = feff_dir / "feff.inp"
                if not input_file.exists():
                    input_file = feff_dir / "chi.dat"

                valid_tasks.append(
                    FeffTask(
                        input_file=input_file,
                        site_index=site_index,
                        frame_index=frame_index,
                    )
                )

            if not valid_tasks:
                console.print(
                    "[red]Error: No valid FEFF output directories found[/red]"
                )
                raise typer.Exit(1)

            console.print(
                f"[cyan]Analyzing {len(valid_tasks)} FEFF output directories...[/cyan]"
            )

            batch = FeffBatch(tasks=valid_tasks, output_dir=output_dir, config=config)
            rp = ResultProcessor(config)
            task_results = {t.task_id: True for t in valid_tasks}

            with create_progress() as progress:
                tid = progress.add_task("Processing outputs...", total=len(valid_tasks))
                groups = rp.load_successful_results(batch, task_results)
                progress.update(
                    tid,
                    completed=len(valid_tasks),
                    description="[green]✓ Complete![/green]",
                )

            frame_averages = rp.create_frame_averages(groups, batch)
            site_averages = rp.create_site_averages(groups, batch)
            overall_average = rp.create_overall_average(list(groups.values()))
            path_contributions = {}
            plot_absorber = absorber or "X"
            plot_edge = edge or config.edge

        # ── Build collection and plot ────────────────────────────────────────
        collection = EXAFSDataCollection(
            kweight_used=config.kweight,
            fourier_params=config.fourier_params,
        )
        if overall_average:
            collection.overall_average = overall_average
        if frame_averages:
            collection.frame_averages = frame_averages
        if site_averages:
            collection.site_averages = site_averages
        if groups:
            collection.individual_spectra = list(groups.values())
        if path_contributions:
            collection.path_contributions = path_contributions

        available_components = []
        missing_components = []
        for component in plot_components:
            if component == PlotComponent.INDIVIDUAL and collection.individual_spectra:
                available_components.append(component)
            elif component == PlotComponent.AVERAGE and collection.overall_average:
                available_components.append(component)
            elif component == PlotComponent.FRAMES and collection.frame_averages:
                available_components.append(component)
            elif component == PlotComponent.SITES and collection.site_averages:
                available_components.append(component)
            elif component == PlotComponent.PATHS:
                if path_contributions:
                    available_components.append(component)
                else:
                    missing_components.append(component)
            else:
                missing_components.append(component)

        if missing_components:
            missing_str = ", ".join([c.value for c in missing_components])
            console.print(
                f"[yellow]Warning: Requested components not available:"
                f" {missing_str}[/yellow]"
            )

        if not available_components:
            console.print(
                "[yellow]Warning: No data available for any requested"
                " plot components[/yellow]"
            )
            return

        plot_individual = PlotComponent.INDIVIDUAL in available_components
        plot_overall = PlotComponent.AVERAGE in available_components
        plot_frames = PlotComponent.FRAMES in available_components
        plot_sites = PlotComponent.SITES in available_components

        component_names = [
            c.value for c in available_components if c != PlotComponent.PATHS
        ]
        filename_base = (
            "_and_".join(component_names) + "_EXAFS" if component_names else "EXAFS"
        )

        plot_config = PlotConfig(
            plot_individual=plot_individual,
            plot_overall_avg=plot_overall,
            plot_frame_avg=plot_frames,
            plot_site_avg=plot_sites,
            plot_paths=want_paths,
            max_paths=max_paths_val,
            absorber=plot_absorber,
            edge=plot_edge,
            style=plot_style,
        )

        if experimental:
            exp_dict, adj_overall = _load_experimental_overlay(
                experimental=experimental,
                experimental_kwargs=experimental_kwargs,
                fourier_params=config.fourier_params,
                s02=s02,
                e0_shift=e0_shift,
                overall_group=collection.overall_average,
                console=console,
            )
            if exp_dict is not None:
                collection.experimental_spectrum = exp_dict
                collection.overall_average = adj_overall

        plot_result = plot_exafs_matplotlib(
            collection=collection,
            config=plot_config,
            output_dir=output_dir,
            filename_base=filename_base,
            show_plot=show_plot,
        )

        components_str = ", ".join(c.value for c in available_components)
        console.print(
            f"[green]✓ Plot generated with components: {components_str}[/green]"
        )
        if plot_individual:
            console.print(f"  Individual spectra: {len(collection.individual_spectra)}")
        if plot_frames:
            console.print(f"  Frame averages: {len(collection.frame_averages)}")
        if plot_sites:
            console.print(f"  Site averages: {len(collection.site_averages)}")

        if plot_result:
            console.print("\n[bold]Generated plots:[/bold]")
            plot_paths_out = None
            if hasattr(plot_result, "plot_paths"):
                if isinstance(plot_result.plot_paths, dict):
                    plot_paths_out = plot_result.plot_paths
                elif hasattr(plot_result.plot_paths, "plot_paths") and isinstance(
                    plot_result.plot_paths.plot_paths, dict
                ):
                    plot_paths_out = plot_result.plot_paths.plot_paths
            if plot_paths_out:
                for fmt, path in plot_paths_out.items():
                    console.print(f"  {fmt.upper()}: {path}")

        # Save averaged groups if requested
        if save_groups:
            console.print("\n[cyan]Saving averaged Larch Groups...[/cyan]")
            save_collection = EXAFSDataCollection(
                kweight_used=config.kweight,
                fourier_params=config.fourier_params,
            )
            if overall_average:
                save_collection.overall_average = overall_average
            save_collection.frame_averages = frame_averages
            save_collection.site_averages = site_averages
            save_collection.individual_spectra = list(groups.values())
            groups_dir = output_dir / "larch_groups"
            saved_dir = save_collection.export_larch_groups(
                output_dir=groups_dir, save_individual=True, save_averages=True
            )
            console.print(f"[green]✓ Larch Groups saved to {saved_dir}[/green]")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1) from e


@app.command("pipeline")
def run_full_pipeline(
    structure: Path = typer.Argument(..., help="Path to structure file"),
    absorber: str = typer.Argument(
        ...,
        help="Absorbing atom symbol, site indices, or combined "
        "(e.g., 'Fe', '0,1,2', or 'Fe:0,1')",
    ),
    output_dir: Path = typer.Option(
        Path("pipeline_output"), "--output", "-o", help="Output directory"
    ),
    config_file: Path | None = typer.Option(
        None, "--config", "-c", help="YAML configuration file"
    ),
    preset: str | None = typer.Option(
        None, "--preset", "-p", help=f"Configuration preset: {list(PRESETS.keys())}"
    ),
    all_sites: bool | None = typer.Option(
        None,
        "--all-sites/--no-all-sites",
        help="Process all sites of the given element",
    ),
    all_frames: bool | None = typer.Option(
        None,
        "--all-frames/--no-all-frames",
        help="Process all frames in trajectory",
    ),
    ase_read_kwargs: str | None = typer.Option(
        None,
        "--ase-kwargs",
        help=(
            "JSON string of ASE read kwargs. Examples: "
            '\'{"index":":"}\' (all frames), '
            '\'{"index":"::10"}\' (every 10th frame), '
            '\'{"format":"vasp"}\' (force format).'
            "NOTE: frame labels in output directories and HDF5 "
            "(frame_0000, frame_0001, ...) are the 0-based "
            "processing order, not original trajectory indices. "
            'With --ase-kwargs {"index":"0::50"}: '
            "frame_0000 -> traj frame 0, frame_0001 -> traj frame 50, etc."
        ),
    ),
    show_plot: bool = typer.Option(False, "--show", help="Display plots interactively"),
    plot_style: str = typer.Option(
        "publication",
        "--style",
        help=(
            "Plot style: 'publication', 'presentation', "
            "or path to matplotlib style file"
        ),
    ),
    save_groups: bool | None = typer.Option(
        None,
        "--save-groups/--no-save-groups",
        help="Save averaged Larch Groups to files (ASCII format)",
    ),
    plot_include: str | None = typer.Option(
        None,
        "--plot-include",
        help=(
            "Comma-separated list of plot components to include. "
            "Options: 'individual' (individual spectra), 'average' (overall average), "
            "'frames' (frame averages), 'sites' (site averages), "
            "'paths' (path contributions panel), and 'all' "
            "(individual, average, frames, sites; add 'paths' explicitly, e.g. 'all,paths'). "
            "Examples: 'average', 'average,frames', 'all,paths'. "
            "Default is 'all'."
        ),
    ),
    use_hdf5: bool | None = typer.Option(
        None,
        "--hdf5/--no-hdf5",
        help=(
            "Write per-site chi(k) and aggregates to a single HDF5 file "
            "instead of many ASCII .dat files. Implies --keep-paths when "
            "'paths' is included in --plot-include. (Default: True)"
        ),
    ),
    write_ensemble: bool = typer.Option(
        True,
        "--ensemble/--no-ensemble",
        help=(
            "Also export a format-4 ensemble_results.h5 archive (with "
            "n_contributors, fourier_params, radius, and /top_paths) for "
            "experimental comparison, fitting, and peak attribution. "
            "Requires --hdf5. (Default: True)"
        ),
    ),
    cluster_mode: str = typer.Option(
        "running_mean",
        "--cluster-mode",
        help=(
            "Path grouping mode for ensemble_results.h5 /top_paths: "
            "'running_mean' (default) or 'valley' (split only at density valleys)."
        ),
    ),
    clean_scratch: bool | None = typer.Option(
        None,
        "--clean-scratch/--no-clean-scratch",
        help=(
            "Remove each scratch calculation directory (frame_XXXX/site_YYYY) "
            "as soon as its chi(k) is validated and committed to the HDF5 "
            "archive, bounding the live directory count to --stream-chunk-size "
            "rather than one per calculation. Directories for failed or "
            "rejected calculations are always kept for inspection. Enabled by "
            "default; requires --hdf5 and --cleanup, and is ignored without "
            "them. Pass --no-clean-scratch to keep every directory and its "
            "chi.dat on disk."
        ),
    ),
    hdf5_file: Path | None = typer.Option(
        None,
        "--hdf5-file",
        help="Path for the HDF5 output file (default: <output_dir>/results.h5).",
    ),
    keep_path_files: bool | None = typer.Option(
        None,
        "--keep-paths/--no-keep-paths",
        help=(
            "Keep per-path feff####.dat files so path contributions can be "
            "extracted.  Automatically enabled when 'paths' is in --plot-include "
            "with --hdf5."
        ),
    ),
    max_paths: int | None = typer.Option(
        None,
        "--max-paths",
        help=(
            "Maximum number of path contributions to display (ranked by peak |chi(R)|)."
        ),
    ),
    stream_chunk_size: int | None = typer.Option(
        None,
        "--stream-chunk-size",
        help=(
            "Number of FEFF calculation directories to run before their "
            "per-path feff####.dat files are read, written to HDF5, and "
            "deleted. Bounds peak on-disk usage to ~one chunk of directories "
            "(critical for large trajectories). Use 0 to process everything in "
            "a single chunk (legacy behaviour). Default: 256."
        ),
    ),
    potential_link_mode: str | None = typer.Option(
        None,
        "--potential-link-mode",
        help=(
            "How precomputed potentials are placed into each frame directory "
            "when --reuse-potentials is used: 'copy' (default, safest), "
            "'hardlink', or 'symlink'. Linking is near-instant and uses no "
            "extra disk (potentials are read-only during path runs), so it is "
            "much faster for large trajectories."
        ),
    ),
    store_path_params: bool | None = typer.Option(
        None,
        "--store-path-params/--no-store-path-params",
        help=(
            "Persist raw per-path FEFF parameters (amp/pha/lam/rep) in the "
            "results HDF5. Off by default: they roughly double the path table "
            "but have no effect on the averaged output (only needed to re-grid "
            "individual path chi(k) later, e.g. in the paths-explorer notebook)."
        ),
    ),
    min_cw_ratio: float | None = typer.Option(
        None,
        "--min-cw-ratio",
        help=(
            "Minimum curved-wave amplitude ratio (0-100) relative to the "
            "strongest path in each calculation. Paths below this threshold are "
            "not stored in the HDF5 (shrinking it several-fold) and are excluded "
            "from path plots. E.g. 5.0 keeps paths with >=5% of the peak "
            "amplitude. The total averaged EXAFS spectrum is unaffected."
        ),
    ),
    cache_dir: Path | None = typer.Option(
        None, "--cache-dir", help="Cache directory for FEFF results"
    ),
    parallel: bool | None = typer.Option(
        None, "--parallel/--sequential", help="Enable parallel processing"
    ),
    workers: int | None = typer.Option(
        None, "--workers", "-w", help="Number of parallel workers"
    ),
    cleanup: bool | None = typer.Option(
        None, "--cleanup/--no-cleanup", help="Clean up intermediate files"
    ),
    force_recalculate: bool | None = typer.Option(
        None, "--force/--no-force", help="Force recalculation even if output exists"
    ),
    precompute_potentials: bool | None = typer.Option(
        None,
        "--reuse-potentials/--no-reuse-potentials",
        help="Reuse precomputed potentials for faster calculations "
        "i.e. compute potentials once for each specified site and "
        "reuse for these for all frames. This is much faster for trajectories. "
        "You may want to also specify --potentials-structure to provide a "
        "specific structure file for the potentials generation.",
    ),
    precompute_potentials_structure_path: Path | None = typer.Option(
        None,
        "--potentials-structure",
        help="Structure file to use for precomputing potentials "
        "(defaults to average of input structures if not provided).",
    ),
    backend: str = typer.Option(
        "feff",
        "--backend",
        help=(
            "Execution backend: 'feff' (default, FEFF8L subprocesses) or "
            "'jax' (in-memory JAX Rehr-Albers genfmt + pathfinder, zero temp files)."
        ),
    ),
    phase_pad_path: Path | None = typer.Option(
        None,
        "--phase-pad",
        help=(
            "Optional precomputed FEFF8L phase.pad file (shared across sites) or "
            "precomputed_potentials directory containing site_XXXX/phase.pad "
            "subdirectories for per-site potentials with --backend jax "
            "(if omitted, per-site potentials are precomputed automatically)."
        ),
    ),
    pw_crit: float = typer.Option(
        0.0,
        "--pw-crit",
        help=(
            "Plane-wave pre-filter threshold (%) for --backend jax pathfinder "
            "(default 0.0 for exact curved-wave enumeration; set >0 to prune weak MS paths at large R)."
        ),
    ),
    # FEFF Input Parameters
    radius: float | None = typer.Option(
        None, "--radius", help="Cluster radius in Angstroms"
    ),
    edge: str | None = typer.Option(
        None, "--edge", help="Absorption edge (K, L1, L2, L3)"
    ),
    # Analysis Parameters
    kmin: float | None = typer.Option(
        None, "--kmin", help="Starting k for Fourier transform (Å⁻¹)"
    ),
    kmax: float | None = typer.Option(
        None, "--kmax", help="Ending k for Fourier transform (Å⁻¹)"
    ),
    kweight: int | None = typer.Option(
        None, "--kweight", help="k-weighting exponent (1, 2, or 3)"
    ),
    dk: float | None = typer.Option(
        None, "--dk", help="Tapering parameter for FT window"
    ),
    dk2: float | None = typer.Option(
        None, "--dk2", help="Second tapering parameter for FT window"
    ),
    window: str | None = typer.Option(
        None, "--window", help=f"Window function: {[w.value for w in WindowType]}"
    ),
    rmax_out: float | None = typer.Option(
        None, "--rmax-out", help="Highest R for output data (Å)"
    ),
    with_phase: bool | None = typer.Option(
        None, "--with-phase/--no-phase", help="Output phase as well as magnitude"
    ),
    nfft: int | None = typer.Option(None, "--nfft", help="Number of FFT points"),
    kstep: float | None = typer.Option(None, "--kstep", help="k-step for FFT (Å⁻¹)"),
    experimental: Path | None = typer.Option(
        None,
        "--experimental",
        "-e",
        help="Optional experimental spectrum file (.prj, .dat, .chi) to overlay in analysis",
    ),
    experimental_kwargs: str | None = typer.Option(
        None,
        "--experimental-kwargs",
        help=(
            "JSON object of reader options forwarded to read_experimental_spectrum, "
            'e.g. \'{"labels": "chi,k"}\' or \'{"group": "Cu_foil"}\''
        ),
    ),
    e0_shift: float = typer.Option(
        0.0,
        "--e0-shift",
        help="Photoelectron threshold energy shift ΔE0 in eV for experimental alignment",
    ),
    s02: float = typer.Option(
        1.0,
        "--s02",
        help="Amplitude reduction factor S02 for experimental alignment",
    ),
) -> None:
    """Run the complete EXAFS processing pipeline.

    The absorber can be specified as:
    - Element symbol (e.g., 'Fe') - uses first site by default
    - Comma-separated indices (e.g., '0,1,2') - uses specific sites
    - Combined format (e.g., 'Fe:0,1') - specific sites of given element

    Use --all-sites with element symbol to process all matching sites.
    Use --all-frames to process all frames in trajectory.
    Use --reuse-potentials to speed up trajectory calculations by precomputing
    potentials once and reusing them (recommended for trajectories with many frames).
    Use --potentials-structure to specify a structure file for precomputing potentials.
    Use --ase-kwargs to pass additional arguments to ase.io.read():
    - '{"index": ":"}' to read all frames
    - '{"index": "0:10"}' to read first 10 frames
    - '{"index": "::10"}' Every 10th frame
    - Other ASE read kwargs like format, parallel, etc.

    Plot components:
    - 'individual': Plot individual spectra (before averaging)
    - 'average': Plot the overall average spectrum (averaged over all sites and frames)
    - 'frames': Plot frame averages (each frame averaged over sites)
    - 'sites': Plot site averages (each site averaged over frames)
    - 'all': Plot all components (individual, average, frames, sites)

    You can combine multiple components with commas, e.g.:
    - 'average,frames': Plot both overall average and frame averages
    - 'average,frames,sites': Plot overall average components with both frame
      and site averages
    """
    if not structure.exists():
        console.print(f"[red]Error: Structure file {structure} not found[/red]")
        raise typer.Exit(1)

    # Scheduler time limits send SIGTERM; stop at the next chunk boundary.
    install_sigterm_handler()

    # Ensure library-level warnings (logger.warning calls) are visible in the terminal.
    import logging as _logging

    if not _logging.root.handlers:
        _logging.basicConfig(
            level=_logging.WARNING, format="%(levelname)s: %(message)s"
        )

    try:
        max_paths_cli = max_paths
        config = load_config(config_file, preset)

        # Resolve CLI-only flags:
        # explicit CLI arg > yaml cli: section > hardcoded default
        _c = load_cli_defaults(config_file)
        all_sites = _resolve_cli_arg(
            all_sites, _get_cli_default(_c, "all_sites"), False
        )
        all_frames = _resolve_cli_arg(
            all_frames, _get_cli_default(_c, "all_frames"), False
        )
        show_plot = _resolve_cli_arg(show_plot, _get_cli_default(_c, "show"), False)
        save_groups = _resolve_cli_arg(
            save_groups, _get_cli_default(_c, "save_groups"), False
        )
        plot_include = _resolve_cli_arg(
            plot_include, _get_cli_default(_c, "plot_include"), "all"
        )
        use_hdf5 = _resolve_cli_arg(use_hdf5, _get_cli_default(_c, "hdf5"), True)
        clean_scratch = _resolve_cli_arg(
            clean_scratch, _get_cli_default(_c, "clean_scratch"), config.clean_scratch
        )
        keep_path_files = _resolve_cli_arg(
            keep_path_files, _get_cli_default(_c, "keep_paths"), False
        )
        max_paths = _resolve_cli_arg(max_paths, _get_cli_default(_c, "max_paths"), None)
        min_cw_ratio = _resolve_cli_arg(
            min_cw_ratio, _get_cli_default(_c, "min_cw_ratio"), None
        )
        # A single knob: --min-cw-ratio prunes weak paths at write time (which
        # also excludes them from path plots) and does not affect the total
        # averaged spectrum.
        config.store_min_cw_ratio = min_cw_ratio
        ase_read_kwargs = _resolve_cli_arg(
            ase_read_kwargs, _get_cli_default(_c, "ase_kwargs"), None
        )
        precompute_potentials = _resolve_cli_arg(
            precompute_potentials,
            _get_cli_default(_c, "reuse_potentials"),
            False,
        )
        _hdf5_file_raw = _resolve_cli_arg(
            hdf5_file, _get_cli_default(_c, "hdf5_file"), None
        )
        hdf5_file = Path(_hdf5_file_raw) if _hdf5_file_raw is not None else None
        # These overlap with FeffConfig fields; cli: section wins over hardcoded
        # default but config file field wins over cli: default.
        parallel = _resolve_cli_arg(
            parallel, _get_cli_default(_c, "parallel"), config.parallel
        )
        cleanup = _resolve_cli_arg(
            cleanup, _get_cli_default(_c, "cleanup"), config.cleanup_feff_files
        )
        # Evicting scratch directories is only safe when their results are being
        # written somewhere durable first, so it is silently off without --hdf5
        # and --cleanup rather than being an error.
        clean_scratch = bool(clean_scratch and use_hdf5 and cleanup)
        force_recalculate = _resolve_cli_arg(
            force_recalculate,
            _get_cli_default(_c, "force_recalculate"),
            config.force_recalculate,
        )

        if precompute_potentials:
            console.print(
                "[dim]--reuse-potentials enabled: precomputing and reusing "
                "potentials across frames[/dim]"
            )

        config = update_config_from_cli_options(
            config,
            # FEFF Input parameters
            radius=radius,
            edge=edge,
            # Analysis parameters
            kmin=kmin,
            kmax=kmax,
            kweight=kweight,
            dk=dk,
            dk2=dk2,
            window=window,
            rmax_out=rmax_out,
            with_phase=with_phase,
            nfft=nfft,
            kstep=kstep,
            # Processing parameters
            parallel=parallel,
            workers=workers,
            force_recalculate=force_recalculate,
            cleanup=cleanup,
            clean_scratch=clean_scratch,
        )

        # Parse ASE read kwargs if provided
        read_kwargs = {"index": ":"} if all_frames else {"index": -1}
        if ase_read_kwargs:
            import json

            try:
                read_kwargs = json.loads(ase_read_kwargs)
                console.print(f"[dim]Using ASE read kwargs: {read_kwargs}[/dim]")
            except json.JSONDecodeError as e:
                console.print(f"[red]Error: Invalid JSON in --ase-kwargs: {e}[/red]")
                raise typer.Exit(1) from e

        # Load structures based on trajectory flag and kwargs
        atoms = ase_read(str(structure), **read_kwargs)
        if not isinstance(atoms, list):
            atoms = [atoms]
        structures = atoms
        console.print(f"[dim]Loaded {len(structures)} frames from file[/dim]")

        # Optionally load structure to precompute potentials for
        precompute_potentials_structure: Atoms | None = None
        if precompute_potentials_structure_path:
            if not precompute_potentials_structure_path.exists():
                console.print(
                    f"[red]Error: Precompute structure file "
                    f"{precompute_potentials_structure_path} not found[/red]"
                )
                raise typer.Exit(1)

            precompute_atoms = ase_read(str(precompute_potentials_structure_path))
            if not isinstance(precompute_atoms, Atoms):
                console.print(
                    "[red]Error: Precompute structure file must contain "
                    "a single structure in a common format (i.e. ASE-readable)[/red]"
                )
                raise typer.Exit(1)

            precompute_potentials_structure = precompute_atoms
            console.print(
                "[dim]Using provided structure for precomputing potentials[/dim]"
            )

        # Resolve output_dir to absolute path
        # immediately to avoid issues with CWD changes
        output_dir = output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        # Use first structure for absorber parsing
        # Note this assumes that the indices are valid for all frames!
        absorber_spec = parse_absorber_specification(absorber, structures[0], all_sites)

        console.print(
            f"[cyan]Running full EXAFS pipeline for "
            f"{absorber_spec['description']}...[/cyan]"
        )

        # Use default cache directory if not specified
        if cache_dir is None:
            cache_dir = DEFAULT_CACHE_DIR

        # The config object returned by update_config_from_cli_options
        # is already a FeffConfig; keep_path_files is set below.
        # Auto-enable keep_path_files when paths plotting is requested with HDF5.
        plot_components_early = parse_plot_components(plot_include)
        want_paths = PlotComponent.PATHS in plot_components_early
        if want_paths and use_hdf5:
            keep_path_files = True
        config.keep_path_files = keep_path_files
        config.max_paths = max_paths_cli

        stream_chunk_size = _resolve_cli_arg(
            stream_chunk_size,
            _get_cli_default(_c, "stream_chunk_size"),
            config.stream_chunk_size,
        )
        if stream_chunk_size is not None:
            config.stream_chunk_size = stream_chunk_size

        potential_link_mode = _resolve_cli_arg(
            potential_link_mode,
            _get_cli_default(_c, "potential_link_mode"),
            config.potential_link_mode,
        )
        if potential_link_mode is not None:
            valid_modes = {"copy", "hardlink", "symlink"}
            if potential_link_mode not in valid_modes:
                console.print(
                    f"[red]Error: --potential-link-mode must be one of "
                    f"{sorted(valid_modes)}, got '{potential_link_mode}'[/red]"
                )
                raise typer.Exit(1)
            config.potential_link_mode = potential_link_mode

        store_path_params = _resolve_cli_arg(
            store_path_params,
            _get_cli_default(_c, "store_path_params"),
            config.store_path_params,
        )
        if store_path_params is not None:
            config.store_path_params = store_path_params

        # Determine HDF5 output path
        effective_hdf5_path: Path | None = None
        if use_hdf5:
            effective_hdf5_path = hdf5_file if hdf5_file else output_dir / "results.h5"
            console.print(f"[dim]HDF5 output: {effective_hdf5_path}[/dim]")

        backend_norm = backend.strip().lower()
        if backend_norm not in {"feff", "jax"}:
            console.print(
                f"[red]Error: --backend must be 'feff' or 'jax', got '{backend}'[/red]"
            )
            raise typer.Exit(1)

        if backend_norm == "jax":
            import importlib.util
            import time

            if importlib.util.find_spec("jax") is None:
                console.print(
                    "[red]Error: --backend jax requires the optional 'jax' extra. "
                    "Install with: pip install 'md-exafs[jax]'[/red]"
                )
                raise typer.Exit(1)

            from larch.xafs.feffrunner import feff8l

            from .feff_input import build_feff_inp, make_potentials_feff_config
            from .jax_backend import run_jax_md_exafs

            # Parse curved-wave threshold from config.criteria if specified (default 4.0%)
            cw_threshold = 4.0
            if config.criteria is not None:
                crit_tokens = str(config.criteria).split()
                if crit_tokens:
                    try:
                        cw_threshold = float(crit_tokens[0])
                    except ValueError:
                        cw_threshold = 4.0

            site_indices = list(absorber_spec["absorber"])
            pot_struct = (
                precompute_potentials_structure
                if precompute_potentials_structure is not None
                else structures[0]
            )
            resolved_phase_pads: Path | dict[int, Path]
            if phase_pad_path is not None:
                if not phase_pad_path.exists():
                    console.print(
                        f"[red]Error: --phase-pad path not found: {phase_pad_path}[/red]"
                    )
                    raise typer.Exit(1)
                if phase_pad_path.is_dir():
                    per_site: dict[int, Path] = {}
                    for s_idx in site_indices:
                        cand = phase_pad_path / f"site_{s_idx:04d}" / "phase.pad"
                        if not cand.exists():
                            console.print(
                                f"[red]Error: Per-site phase.pad not found: {cand}[/red]"
                            )
                            raise typer.Exit(1)
                        per_site[s_idx] = cand.resolve()
                    resolved_phase_pads = per_site
                else:
                    resolved_phase_pads = phase_pad_path.resolve()
            else:
                pot_root = output_dir / "precomputed_potentials"
                per_site = {}
                pot_cfg = make_potentials_feff_config(config)
                for s_idx in site_indices:
                    site_pot_dir = pot_root / f"site_{s_idx:04d}"
                    site_pot_dir.mkdir(parents=True, exist_ok=True)
                    pad_file = site_pot_dir / "phase.pad"
                    if force_recalculate or not pad_file.exists():
                        console.print(
                            f"[cyan]Precomputing FEFF8L potential for site {s_idx} "
                            f"in {site_pot_dir}...[/cyan]"
                        )
                        feff_inp_path = site_pot_dir / "feff.inp"
                        build_feff_inp(
                            pot_struct,
                            config=pot_cfg,
                            absorber_idx=s_idx,
                            output_path=feff_inp_path,
                        )
                        # Strip FEFF9 COREHOLE cards incompatible with FEFF8L RDINP
                        cleaned = [
                            ln
                            for ln in feff_inp_path.read_text(
                                encoding="utf-8"
                            ).splitlines()
                            if not ln.strip().upper().startswith("COREHOLE")
                        ]
                        feff_inp_path.write_text(
                            "\n".join(cleaned) + "\n", encoding="utf-8"
                        )
                        feff8l(folder=str(site_pot_dir), verbose=False)
                        if not pad_file.exists():
                            console.print(
                                f"[red]Error: FEFF8L did not produce {pad_file}[/red]"
                            )
                            raise typer.Exit(1)
                    per_site[s_idx] = pad_file.resolve()
                resolved_phase_pads = per_site

            ensemble_out = (
                hdf5_file.resolve()
                if hdf5_file is not None
                else output_dir / "ensemble_results.h5"
            )
            n_tasks = len(structures) * len(site_indices)
            console.print(
                f"[cyan]Running JAX MD-EXAFS backend on {len(structures)} frames "
                f"x {len(site_indices)} site(s) (workers={workers or 1}) -> {ensemble_out}...[/cyan]"
            )
            t0 = time.perf_counter()
            with create_progress() as progress:
                jax_task_id = progress.add_task("JAX MD-EXAFS...", total=n_tasks)
                run_jax_md_exafs(
                    frames=structures,
                    absorber_indices=site_indices,
                    phase_pads=resolved_phase_pads,
                    output_h5=ensemble_out,
                    config=config,
                    cw_threshold=cw_threshold,
                    pw_crit=pw_crit,
                    store_paths=True,
                    store_min_cw_ratio=min_cw_ratio,
                    n_workers=workers,
                    write_ensemble=write_ensemble,
                    cluster_mode=cluster_mode,
                    progress_callback=lambda n: progress.advance(jax_task_id, n),
                )
            elapsed = time.perf_counter() - t0
            console.print(
                f"[green]✓ JAX MD-EXAFS complete: {n_tasks} tasks in {elapsed:.2f}s "
                f"({elapsed / max(n_tasks, 1) * 1e3:.1f} ms/task) -> {ensemble_out}[/green]"
            )
            if show_plot or experimental is not None or plot_include != "all":
                console.print(
                    "[yellow]Note: Inline plotting and experimental overlays are not yet "
                    "run automatically by --backend jax; run `md-exafs analyze` on "
                    f"{ensemble_out} to plot.[/yellow]"
                )
            return

        processor = PipelineProcessor(
            config=config,
            max_workers=workers,
            cache_dir=cache_dir,
            force_recalculate=force_recalculate,
            hdf5_path=effective_hdf5_path,
        )

        with create_progress() as progress:
            input_task_id = progress.add_task(
                "Generating FEFF inputs...", total=None, visible=False
            )
            copy_task_id = progress.add_task(
                "Distributing potentials...", total=None, visible=False
            )
            chunk_task_id = progress.add_task(
                "Streaming chunks...", total=None, visible=False
            )
            feff_task_id = progress.add_task("FEFF calculations...", total=None)
            read_task_id = progress.add_task(
                "Reading path files...", total=None, visible=False
            )
            hdf5_task_id = progress.add_task(
                "Averaging paths & writing HDF5...", total=None, visible=False
            )

            chunk_shown = False
            input_shown = False
            copy_shown = False

            def input_progress_callback(completed: int, total: int):
                """Show FEFF input-file generation progress (Stage A)."""
                nonlocal input_shown
                input_shown = True
                progress.update(
                    input_task_id,
                    visible=True,
                    completed=completed,
                    total=total,
                    description=f"Generating FEFF inputs: {completed}/{total} frames",
                )

            def copy_progress_callback(completed: int, total: int):
                """Show precomputed-potential distribution progress."""
                nonlocal copy_shown
                copy_shown = True
                progress.update(
                    copy_task_id,
                    visible=True,
                    completed=completed,
                    total=total,
                    description=f"Distributing potentials: {completed}/{total} files",
                )

            def chunk_progress_callback(chunk_index: int, n_chunks: int):
                """Show which disk-bounded streaming chunk is running."""
                nonlocal chunk_shown
                chunk_shown = True
                progress.update(
                    chunk_task_id,
                    visible=True,
                    completed=chunk_index,
                    total=n_chunks,
                    description=(
                        f"Streaming chunk {chunk_index}/{n_chunks} "
                        "(run \u2192 read \u2192 write \u2192 delete)"
                    ),
                )

            def progress_callback(completed: int, total: int):
                """Update progress bar with FEFF calculation progress."""
                progress.update(
                    feff_task_id,
                    completed=completed,
                    total=total,
                    description=f"FEFF calculations: {completed}/{total}",
                )

            read_shown = False
            hdf5_shown = False

            def path_read_progress_callback(completed: int, total: int):
                """Update progress bar for reading per-path feffNNNN.dat files."""
                nonlocal read_shown
                read_shown = True
                progress.update(
                    read_task_id,
                    visible=True,
                    completed=completed,
                    total=total,
                    description=f"Reading path files: {completed}/{total} dirs",
                )

            def hdf5_progress_callback(
                completed: int, total: int, phase: str | None = None
            ):
                """Update progress bar for averaging & writing HDF5 paths.

                ``phase`` distinguishes the aggregation pass (reading every
                stored path row back and bucketing it) from the finalize/write
                pass, so the bar's units are unambiguous.
                """
                nonlocal hdf5_shown
                hdf5_shown = True
                if phase == "aggregating":
                    label = f"Averaging paths (aggregating): {completed}/{total}"
                elif phase == "writing":
                    label = f"Averaging paths (writing): {completed}/{total} groups"
                else:
                    label = f"Averaging paths & writing HDF5: {completed}/{total}"
                progress.update(
                    hdf5_task_id,
                    visible=True,
                    completed=completed,
                    total=total,
                    description=label,
                )

            # Trajectory processing
            final_group, frame_averages, actual_site_averages, individual_groups = (
                processor.process_trajectory(
                    structures=structures,
                    absorber=absorber_spec["absorber"],
                    output_dir=output_dir,
                    parallel=parallel,
                    progress_callback=progress_callback,
                    hdf5_progress_callback=hdf5_progress_callback,
                    path_read_progress_callback=path_read_progress_callback,
                    chunk_progress_callback=chunk_progress_callback,
                    copy_progress_callback=copy_progress_callback,
                    input_progress_callback=input_progress_callback,
                    precompute_potentials=precompute_potentials,
                    precompute_potentials_structure=precompute_potentials_structure,
                )
            )

            # Mark as complete
            if input_shown:
                progress.update(
                    input_task_id,
                    description="[green]✓ FEFF inputs generated![/green]",
                )
            if copy_shown:
                progress.update(
                    copy_task_id,
                    description="[green]✓ Potentials distributed![/green]",
                )
            progress.update(
                feff_task_id,
                description="[green]✓ FEFF calculations complete![/green]",
            )
            if chunk_shown:
                progress.update(
                    chunk_task_id,
                    description="[green]✓ Streaming chunks complete![/green]",
                )
            if read_shown:
                progress.update(
                    read_task_id,
                    description="[green]✓ Path files read![/green]",
                )
            if hdf5_shown:
                progress.update(
                    hdf5_task_id,
                    description="[green]✓ Averaging paths"
                    " & writing HDF5 complete![/green]",
                )

        console.print("\n[bold green]✓ Pipeline completed successfully![/bold green]")
        console.print(f"  Output directory: {output_dir}")
        console.print(
            f"  Processing mode: "
            f"{'trajectory' if len(structures) > 1 else 'single structure'}"
        )
        console.print(f"  Successful calculations: {len(individual_groups)}")

        # Export format-4 ensemble archive alongside results.h5 for fit/attribution APIs
        if (
            write_ensemble
            and use_hdf5
            and effective_hdf5_path is not None
            and effective_hdf5_path.exists()
        ):
            try:
                from .execution import export_ensemble

                ensemble_out = output_dir / "ensemble_results.h5"
                export_ensemble(
                    effective_hdf5_path,
                    ensemble_out,
                    fourier_params=config.fourier_params,
                    radius=config.radius,
                    cluster_mode=cluster_mode,
                )
                console.print(
                    f"[green]✓ Format-4 ensemble archive written: {ensemble_out}[/green]"
                )
            except Exception as ens_err:  # noqa: BLE001
                console.print(
                    f"[yellow]Warning: Could not export ensemble_results.h5: "
                    f"{ens_err}[/yellow]"
                )

        # Generate plots if show_plot is enabled, experimental overlay given, or custom plot components specified
        if show_plot or experimental is not None or plot_include != "all":
            console.print("\n[cyan]Generating plots...[/cyan]")

            # Parse plot components and create plot
            plot_components = parse_plot_components(plot_include)
            want_paths = PlotComponent.PATHS in plot_components

            # Build PathAggregator from HDF5 if paths were stored
            path_contributions: dict = {}
            if want_paths and effective_hdf5_path and effective_hdf5_path.exists():
                try:
                    from .exafs_data import PathAggregator
                    from .hdf5_store import ExafsHDF5Store

                    store = ExafsHDF5Store(effective_hdf5_path, config=config, mode="r")
                    agg = PathAggregator()
                    for (
                        path_key,
                        info,
                        _frame_idx,
                        _site_idx,
                    ) in store.iter_path_contributions():
                        # info already carries frame_index/site_index
                        agg.add({path_key: info})
                    path_contributions = agg.finalize(config.fourier_params)
                    store.close()
                    if path_contributions:
                        if min_cw_ratio is not None:
                            from .exafs_data import filter_path_contributions

                            path_contributions = filter_path_contributions(
                                path_contributions,
                                min_cw_ratio=min_cw_ratio,
                            )
                        console.print(
                            f"[dim]Path contributions:"
                            f" {len(path_contributions)} unique paths[/dim]"
                        )
                    else:
                        # Diagnose why paths are missing
                        _diagnose_missing_paths(
                            effective_hdf5_path, output_dir, console
                        )
                except Exception as exc:  # noqa: BLE001
                    console.print(
                        f"[yellow]Warning: Could not load path"
                        f" contributions: {exc}[/yellow]"
                    )

            # Create collection with all available data
            collection = EXAFSDataCollection(
                kweight_used=config.kweight,
                fourier_params=config.fourier_params,
            )

            # Set data based on what's available
            if final_group:
                collection.overall_average = final_group
            if frame_averages:
                collection.frame_averages = frame_averages
            if actual_site_averages:
                collection.site_averages = actual_site_averages
            if individual_groups:
                collection.individual_spectra = individual_groups
            if path_contributions:
                collection.path_contributions = path_contributions

            # Check what components are available and warn if requested but missing
            available_components = []
            missing_components = []

            for component in plot_components:
                if (
                    component == PlotComponent.INDIVIDUAL
                    and collection.individual_spectra
                ):
                    available_components.append(component)
                elif component == PlotComponent.AVERAGE and collection.overall_average:
                    available_components.append(component)
                elif component == PlotComponent.FRAMES and collection.frame_averages:
                    available_components.append(component)
                elif component == PlotComponent.SITES and collection.site_averages:
                    available_components.append(component)
                elif component == PlotComponent.PATHS:
                    if path_contributions:
                        available_components.append(component)
                    else:
                        missing_components.append(component)
                else:
                    missing_components.append(component)

            if missing_components:
                missing_str = ", ".join([c.value for c in missing_components])
                console.print(
                    f"[yellow]Warning: Requested components not available: "
                    f"{missing_str}[/yellow]"
                )

            if available_components:
                # Determine plot flags
                plot_individual = PlotComponent.INDIVIDUAL in available_components
                plot_overall = PlotComponent.AVERAGE in available_components
                plot_frames = PlotComponent.FRAMES in available_components
                plot_sites = PlotComponent.SITES in available_components

                # Generate filename (exclude PATHS from the name)
                component_names = [
                    c.value for c in available_components if c != PlotComponent.PATHS
                ]
                filename_base = "_and_".join(component_names) + "_EXAFS"

                # Create plot configuration
                plot_config = PlotConfig(
                    plot_individual=plot_individual,
                    plot_overall_avg=plot_overall,
                    plot_frame_avg=plot_frames,
                    plot_site_avg=plot_sites,
                    plot_paths=want_paths,
                    max_paths=max_paths,
                    absorber=absorber_spec["element"],  # Generic absorber for analysis
                    edge=config.edge,
                    style=plot_style,
                )

                if experimental:
                    exp_dict, adj_overall = _load_experimental_overlay(
                        experimental=experimental,
                        experimental_kwargs=experimental_kwargs,
                        fourier_params=config.fourier_params,
                        s02=s02,
                        e0_shift=e0_shift,
                        overall_group=collection.overall_average,
                        console=console,
                    )
                    if exp_dict is not None:
                        collection.experimental_spectrum = exp_dict
                        collection.overall_average = adj_overall

                # Generate plot using new matplotlib function
                _plot_result = plot_exafs_matplotlib(
                    collection=collection,
                    config=plot_config,
                    output_dir=output_dir,
                    filename_base=filename_base,
                    show_plot=show_plot,
                )

                # Success message
                components_str = ", ".join(c.value for c in available_components)
                console.print(
                    f"[green]✓ Plot generated with components: {components_str}[/green]"
                )

                # Additional info
                if plot_individual:
                    console.print(
                        f"  Individual spectra: {len(collection.individual_spectra)}"
                    )
                if plot_frames:
                    console.print(f"  Frame averages: {len(collection.frame_averages)}")
                if plot_sites:
                    console.print(f"  Site averages: {len(collection.site_averages)}")

            else:
                console.print(
                    "[yellow]Warning: No data available for any requested "
                    "plot components[/yellow]"
                )
        else:
            console.print("  Note: Use --show or --plot-include to generate plots")

        # Save averaged groups if requested
        if save_groups:
            console.print("\n[cyan]Saving averaged Larch Groups...[/cyan]")

            # Create collection with all the computed data
            collection = EXAFSDataCollection(
                kweight_used=config.kweight,
                fourier_params=config.fourier_params,
            )

            if final_group:
                collection.overall_average = final_group

            collection.frame_averages = frame_averages
            collection.site_averages = actual_site_averages
            collection.individual_spectra = individual_groups

            # Save to subdirectory
            groups_dir = output_dir / "larch_groups"
            saved_dir = collection.export_larch_groups(
                output_dir=groups_dir, save_individual=True, save_averages=True
            )

            console.print(f"[green]✓ Larch Groups saved to {saved_dir}[/green]")
            console.print(
                "  Use EXAFSDataCollection.load_larch_groups() to load them back"
            )

    except RunStoppedError as e:
        console.print(f"[yellow]Stopped: {e}[/yellow]")
        raise typer.Exit(1) from e
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1) from e


@app.command("cache")
def manage_cache(
    action: str = typer.Argument(..., help="Cache action: info, clear"),
    cache_dir: Path | None = typer.Option(
        None, "--cache-dir", help="Custom cache directory"
    ),
) -> None:
    """Manage processing cache."""
    if action not in ["info", "clear"]:
        console.print(
            f"[red]Error: Unknown action '{action}'. Use 'info' or 'clear'[/red]"
        )
        raise typer.Exit(1)

    try:
        cache_path = cache_dir or DEFAULT_CACHE_DIR
        processor = PipelineProcessor(
            config=FeffConfig(),
            cache_dir=cache_path,
        )

        if action == "info":
            cache_info = processor.get_cache_info()
            console.print("[cyan]Cache Information[/cyan]")
            console.print(f"  Enabled: {'✓' if cache_info['enabled'] else '✗'}")
            if cache_info["enabled"]:
                console.print(f"  Directory: {cache_info['cache_dir']}")
                console.print(f"  Files: {cache_info['files']}")
                console.print(f"  Size: {cache_info['size_mb']:.2f} MB")
            else:
                console.print("  Cache is disabled")

        elif action == "clear":
            cache_info = processor.get_cache_info()
            if cache_info["enabled"] and cache_info["files"] > 0:
                cleared_count = processor.clear_cache()
                console.print(
                    f"[green]✓ Cleared {cleared_count} cache files "
                    f"({cache_info['size_mb']:.2f} MB)[/green]"
                )
            else:
                console.print("[yellow]Cache is empty or disabled[/yellow]")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1) from e


@app.command("config-example")
def create_config_example(
    output_file: Path = typer.Option(
        Path("exafs_config.yaml"), "--output", "-o", help="Output file path"
    ),
    preset: str = typer.Option(
        "publication", "--preset", "-p", help=f"Base preset: {list(PRESETS.keys())}"
    ),
) -> None:
    """Create an example configuration file by copying a preset.

    This copies the preset YAML file to your specified location,
    which you can then customize for your specific needs.
    """
    if preset not in PRESETS:
        console.print(f"[red]Error: Unknown preset '{preset}'[/red]")
        console.print(f"[dim]Available presets: {', '.join(PRESETS.keys())}[/dim]")
        raise typer.Exit(1)

    try:
        # Get the preset YAML file path
        preset_dir = Path(__file__).parent / "feff_configs"
        preset_file = preset_dir / f"{preset}.yaml"

        if not preset_file.exists():
            console.print(f"[red]Error: Preset file not found: {preset_file}[/red]")
            raise typer.Exit(1)

        # Copy the preset file to the output location
        import shutil

        shutil.copy2(preset_file, output_file)

        console.print(f"[green]✓ Configuration file created: {output_file}[/green]")
        console.print(f"  Based on '{preset}' preset")
        console.print(
            "  [dim]Edit this file to customize parameters for your analysis[/dim]"
        )

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1) from e


@app.command("debye-waller")
def debye_waller(
    trajectory: Path = typer.Argument(
        ..., help="Path to trajectory file (any ASE-readable format)"
    ),
    prefix: str = typer.Option(
        "",
        "--prefix",
        "-p",
        help="Output file prefix (defaults to trajectory file stem)",
    ),
    skip_frames: int = typer.Option(
        0, "--skip-frames", "-s", help="Number of frames to skip at the start"
    ),
    no_align: bool = typer.Option(
        False, "--no-align", help="Skip Kabsch alignment (use raw unwrapped positions)"
    ),
    site: str = typer.Option(
        "",
        "--site",
        help=(
            "Absorber site for MSRD analysis. "
            "Formats: 'K' (all K atoms), 'K.0' (first K), 'K.0-2' (first three K), "
            "'11' (atom index 11), '11-20' (indices 11-20, inclusive). "
            "Indices are 0-based, matching the pipeline absorber convention."
        ),
    ),
    cutoff: float = typer.Option(3.5, "--cutoff", "-r", help="Neighbor cutoff in Å"),
    cutoff_3body: float = typer.Option(
        0.0,
        "--cutoff-3body",
        help=(
            "Maximum effective path length Reff (half total path length, Å) "
            "for 3-body paths — comparable to FEFF's path-length cutoff "
            "(FEFF cuts on total path length = 2×Reff). Triangles whose "
            "half-perimeter exceeds this are excluded. "
            "Set to 0 to skip 3-body paths entirely."
        ),
    ),
    tol_dist: float = typer.Option(
        0.1, "--tol-dist", help="Distance grouping tolerance in Å"
    ),
    tol_angle: float = typer.Option(
        5.0, "--tol-angle", help="Angle grouping tolerance in degrees"
    ),
    include_hydrogen: bool = typer.Option(
        False,
        "--include-hydrogen",
        help=(
            "Include hydrogen atoms in the neighbor search "
            "for MSRD paths (excluded by default)."
        ),
    ),
) -> None:
    r"""Compute Debye-Waller factors and MSRD from an MD trajectory.

    Always writes:

    \b
      <prefix>_with_adp.cif    CIF with anisotropic displacement parameters
      <prefix>_bfactors.png    B-factor scatter plot per atom / element
      <prefix>_msrd.png        σ² vs Reff plot (only when --site is given)
      <prefix>_msrd_paths.csv  MSRD path table (only when --site is given)
    """
    from rich.table import Table

    from .debye_waller_core import (
        _max_safe_mic_cutoff,
        calculate_grouped_msrd,
        compute_adp_results,
        load_trajectory,
        msrd_to_dataframe,
        parse_site_specification,
        plot_bfactors,
        plot_sigma2_vs_reff,
        process_trajectory,
        save_cif_with_adp,
    )

    # ── Resolve output prefix ─────────────────────────────────────────────
    out_prefix = prefix if prefix else trajectory.stem

    # ── Load ──────────────────────────────────────────────────────────────
    console.print(
        f"[bold]Loading trajectory:[/bold] [cyan]{trajectory}[/cyan]"
        + (f" (skipping {skip_frames} frames)" if skip_frames else "")
    )
    try:
        structures = load_trajectory(trajectory, skip_frames=skip_frames)
    except (OSError, ValueError) as exc:
        console.print(f"[red]Error loading trajectory: {exc}[/red]")
        raise typer.Exit(1) from exc

    n_frames = len(structures)
    n_atoms = len(structures[0])
    elements_str = ", ".join(sorted(set(structures[0].get_chemical_symbols())))
    console.print(
        f"  [green]✓[/green] {n_frames} frames · {n_atoms} atoms · "
        f"elements: {elements_str}"
    )

    # ── Validate cutoffs against the safe MIC radius for this cell ──────────
    max_safe_cutoff = _max_safe_mic_cutoff(structures[0].get_cell().complete())
    if max_safe_cutoff is not None:
        for cutoff_name, cutoff_value in [
            ("--cutoff", cutoff),
            ("--cutoff-3body", cutoff_3body if cutoff_3body > 0 else None),
        ]:
            if cutoff_value is not None and cutoff_value > max_safe_cutoff:
                console.print(
                    f"[yellow]⚠ Warning:[/yellow] {cutoff_name}={cutoff_value:.3f} Å "
                    f"exceeds the maximum safe MIC cutoff for this unit cell "
                    f"([bold]{max_safe_cutoff:.3f} Å[/bold]). Distances may be "
                    f"ambiguous because the sphere overlaps with its own periodic "
                    f"images. Consider using a supercell or reducing {cutoff_name} "
                    f"to ≤ {max_safe_cutoff:.3f} Å."
                )

    # ── Unwrap & align ────────────────────────────────────────────────────
    with console.status(
        "[bold]Unwrapping PBC" + (" and Kabsch-aligning" if not no_align else "") + "…"
    ):
        unwrapped = process_trajectory(structures, align=not no_align)
    console.print(
        f"  [green]✓[/green] Positions processed "
        f"({'aligned' if not no_align else 'no alignment'}) · "
        f"shape: {unwrapped.shape}"
    )

    # ── ADP / B-factors ───────────────────────────────────────────────────
    with console.status("[bold]Computing ADP tensors…"):
        results = compute_adp_results(structures, unwrapped)

    b_factors = results["b_factors"]
    atom_names = results["atom_names"]
    import numpy as _np

    unique_elements = sorted(set(atom_names))

    # Summary table
    summary_table = Table(title="Debye-Waller factors by element", show_header=True)
    summary_table.add_column("Element")
    summary_table.add_column("N atoms", justify="right")
    summary_table.add_column("Mean B (Å²)", justify="right")
    summary_table.add_column("Std B (Å²)", justify="right")
    summary_table.add_column("Min B (Å²)", justify="right")
    summary_table.add_column("Max B (Å²)", justify="right")
    for el in unique_elements:
        mask = _np.array([n == el for n in atom_names])
        bv = b_factors[mask]
        summary_table.add_row(
            el,
            str(int(mask.sum())),
            f"{_np.mean(bv):.4f}",
            f"{_np.std(bv):.4f}",
            f"{_np.min(bv):.4f}",
            f"{_np.max(bv):.4f}",
        )
    console.print(summary_table)
    console.print(f"  Overall mean B-factor: [bold]{_np.mean(b_factors):.4f}[/bold] Å²")

    # ── Save CIF ──────────────────────────────────────────────────────────
    cif_path = Path(f"{out_prefix}_with_adp.cif")
    cif_path.write_text(save_cif_with_adp(results))
    console.print(f"  [green]✓[/green] CIF saved → [cyan]{cif_path}[/cyan]")

    # ── B-factor plot ─────────────────────────────────────────────────────
    bfactor_plot_path = Path(f"{out_prefix}_bfactors.png")
    plot_bfactors(results, output_path=bfactor_plot_path)
    console.print(
        f"  [green]✓[/green] B-factor plot → [cyan]{bfactor_plot_path}[/cyan]"
    )

    # ── MSRD ──────────────────────────────────────────────────────────────
    if not site:
        console.print("[dim]No --site specified; skipping MSRD analysis.[/dim]")
        return

    symbols = structures[0].get_chemical_symbols()
    try:
        central_indices = parse_site_specification(site, symbols)
    except ValueError as exc:
        console.print(f"[red]Site specification error: {exc}[/red]")
        raise typer.Exit(1) from exc

    console.print(
        f"\n[bold]MSRD analysis:[/bold] site=[cyan]{site}[/cyan] "
        f"({len(central_indices)} absorber(s)) · cutoff={cutoff} Å"
        + (f" · 3-body cutoff={cutoff_3body} Å" if cutoff_3body > 0 else "")
    )

    with console.status("[bold]Computing MSRD paths…"):
        res_2b, res_3b = calculate_grouped_msrd(
            structures,
            central_indices,
            site,
            cutoff=cutoff,
            tol_dist=tol_dist,
            tol_angle=tol_angle,
            cutoff_3body=cutoff_3body if cutoff_3body > 0 else 0,
            exclude_hydrogen=not include_hydrogen,
        )

    # ── Path summary tables ───────────────────────────────────────────────
    if res_2b:
        t2 = Table(title="2-Body MSRD Paths", show_header=True)
        for col, just in [
            ("Path type", "left"),
            ("Reff (Å)", "right"),
            ("σ² (Å²)", "right"),
            ("σ² thermal (Å²)", "right"),
            ("Count", "right"),
            ("MD mult. est.", "right"),
        ]:
            t2.add_column(col, justify=just)
        for r in res_2b:
            t2.add_row(
                r["type"],
                f"{r['reff']:.4f}",
                f"{r['sigma2']:.6f}",
                f"{r['sigma2_thermal_A2']:.6f}",
                str(r["count"]),
                f"{r['count'] / len(central_indices):.1f}",
            )
        console.print(t2)

    if res_3b:
        t3 = Table(title="3-Body MSRD Paths", show_header=True)
        for col, just in [
            ("Path type", "left"),
            ("Reff (Å)", "right"),
            ("σ² (Å²)", "right"),
            ("σ² thermal (Å²)", "right"),
            ("Angle (°)", "right"),
            ("FEFF β (°)", "right"),
            ("Count", "right"),
            ("MD mult. est.", "right"),
        ]:
            t3.add_column(col, justify=just)
        for r in res_3b:
            t3.add_row(
                r["type"],
                f"{r['reff']:.4f}",
                f"{r['sigma2']:.6f}",
                f"{r['sigma2_thermal_A2']:.6f}",
                f"{r['internal_angle_deg']:.1f}",
                f"{r['feff_beta_deg']:.1f}",
                str(r["count"]),
                f"{2 * r['count'] / len(central_indices):.1f}",
            )
        console.print(t3)

    if not res_2b and not res_3b:
        console.print(
            "[yellow]No MSRD paths found. Try increasing the cutoff.[/yellow]"
        )
        return

    console.print(
        f"\n  [green]✓[/green] Found [bold]{len(res_2b)}[/bold] two-body and "
        f"[bold]{len(res_3b)}[/bold] three-body paths."
    )

    # ── CSV ───────────────────────────────────────────────────────────────
    msrd_df = msrd_to_dataframe(res_2b, res_3b, n_absorbers=len(central_indices))
    site_label = site.replace(" ", "_")
    csv_path = Path(f"{out_prefix}_msrd_paths_{site_label}.csv")
    msrd_df.to_csv(csv_path, index=False)
    console.print(f"  [green]✓[/green] MSRD CSV → [cyan]{csv_path}[/cyan]")

    # ── σ² vs Reff plot ───────────────────────────────────────────────────
    msrd_plot_path = Path(f"{out_prefix}_msrd_{site_label}.png")
    plot_sigma2_vs_reff(res_2b, res_3b, output_path=msrd_plot_path)
    console.print(f"  [green]✓[/green] σ² vs Reff plot → [cyan]{msrd_plot_path}[/cyan]")


@app.command("export-ensemble")
def export_ensemble_cmd(
    results_h5: Path = typer.Argument(
        ...,
        help="Path to a pipeline results.h5 file (ExafsHDF5Store).",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Destination path (default: ensemble_results.h5 next to results.h5).",
    ),
    top_n_paths: int = typer.Option(
        25,
        "--top-n-paths",
        help="Maximum number of top path groups to store in /top_paths.",
    ),
    cluster_mode: str = typer.Option(
        "running_mean",
        "--cluster-mode",
        help="Path grouping: 'running_mean' (historical) or 'valley' (split only at density valleys between shells).",
    ),
) -> None:
    """Convert a pipeline results.h5 store into a format-4 ensemble_results.h5 archive."""
    from .execution import export_ensemble

    try:
        out_path = export_ensemble(
            results_h5,
            output,
            top_n_paths=top_n_paths,
            cluster_mode=cluster_mode,
        )
        console.print(
            f"[green]✓ Format-4 ensemble archive written to {out_path}[/green]"
        )
    except Exception as exc:
        console.print(f"[red]Error exporting ensemble archive: {exc}[/red]")
        raise typer.Exit(1) from exc


@app.command("install-skill")
def install_skill_cmd(
    skill_name: str = typer.Argument(
        "md-exafs-exp-comparison",
        help="Name of the bundled agent skill to install.",
    ),
    local: bool = typer.Option(
        False,
        "--local",
        help="Install into ./.agents/skills/ instead of ~/.agents/skills/.",
    ),
    target: Path | None = typer.Option(
        None,
        "--target",
        help="Custom skills root directory (e.g. ~/.claude/skills). Overrides --local.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Overwrite an existing installed skill directory.",
    ),
    list_skills: bool = typer.Option(
        False,
        "--list",
        help="List bundled agent skills and exit.",
    ),
) -> None:
    """Install a bundled AI coding-agent skill (SKILL.md + helper scripts)."""
    import shutil
    from importlib import resources

    skills_root = resources.files("md_exafs").joinpath("skills")
    available = sorted(
        entry.name
        for entry in skills_root.iterdir()
        if entry.is_dir() and entry.joinpath("SKILL.md").is_file()
    )

    if list_skills:
        for name in available:
            console.print(name)
        return

    if skill_name not in available:
        choices = ", ".join(available) if available else "(none)"
        console.print(
            f"[red]Unknown skill {skill_name!r}. Available skills: {choices}[/red]"
        )
        raise typer.Exit(1)

    if target is not None:
        dest_root = target.expanduser().resolve()
    elif local:
        dest_root = (Path.cwd() / ".agents" / "skills").resolve()
    else:
        dest_root = (Path.home() / ".agents" / "skills").resolve()

    dest_dir = dest_root / skill_name
    if dest_dir.exists() or dest_dir.is_symlink():
        if not force:
            console.print(
                f"[red]Destination already exists: {dest_dir}[/red]\n"
                "Re-run with --force to overwrite."
            )
            raise typer.Exit(1)
        if dest_dir.is_symlink() or dest_dir.is_file():
            dest_dir.unlink()
        else:
            shutil.rmtree(dest_dir)

    dest_root.mkdir(parents=True, exist_ok=True)
    skill_res = skills_root.joinpath(skill_name)
    with resources.as_file(skill_res) as src_path:
        shutil.copytree(
            src_path,
            dest_dir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    console.print(f"[green]✓ Installed skill '{skill_name}' to {dest_dir}[/green]")


if __name__ == "__main__":
    app()
