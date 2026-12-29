"""
CLI entry point for the NV Maser Digital Twin.

Usage::

    python -m nv_maser train              # Train the shimming controller
    python -m nv_maser demo               # Run the real-time dashboard with trained model
    python -m nv_maser evaluate           # Run evaluation metrics on test disturbances
    python -m nv_maser visualize-coils    # Show coil influence matrix plots
    python -m nv_maser fieldmap           # Export simulated B0 as a FieldMap .npz
    python -m nv_maser serve              # Launch the inference server
    python -m nv_maser config             # Show the effective configuration

Settings are layered, lowest to highest precedence: built-in defaults, a YAML
file (``--config`` or ``NV_MASER_CONFIG``), ``NV_MASER__SECTION__KEY``
environment variables, and the flags given on the command line. See
:mod:`nv_maser.config_loader`. The global flags (``--config``, ``--device``,
``--arch``, ``--epochs``, ``--samples``) may be written before or after the
command.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Any

from . import __version__
from .config import ModelArchitecture, SimConfig
from .config_loader import (
    ENV_CONFIG_FILE,
    ENV_OVERRIDE_PREFIX,
    ConfigError,
    LoadedConfig,
    load_config,
    merge_config,
)


def _deep_merge_config(base: SimConfig, overrides: dict | None) -> SimConfig:
    """Deep merge YAML overrides on top of *base*.

    Only keys present in *overrides* are changed; nested sub-configs are merged
    field-by-field rather than completely replaced.  This means a YAML file that
    only contains ``training.epochs: 10`` will not wipe out the rest of the
    training defaults.  An empty file (``None``) changes nothing.

    Kept for the scripts that import it; new code should call
    :func:`nv_maser.config_loader.load_config`.
    """
    return merge_config(base, overrides)


def cmd_train(config: SimConfig) -> None:
    from .model.training import Trainer
    from .tracking import ExperimentTracker
    from .viz.plots import plot_training_history

    tracker = ExperimentTracker()
    trainer = Trainer(config, tracker=tracker)
    history = trainer.train()
    plot_training_history(history, save_path="training_curves.png")


def cmd_demo(config: SimConfig) -> None:
    from .model.training import Trainer

    try:
        from .viz.dashboard import run_dashboard
    except ImportError as exc:
        raise SystemExit(
            "The demo dashboard requires the optional viz dependencies "
            '(PyQt6 + pyqtgraph). Install them with: pip install -e ".[viz]"'
        ) from exc

    trainer = Trainer(config)
    trainer.load_best()
    trainer.model.eval()
    run_dashboard(trainer.env, trainer.model, trainer.influence_tensor, config)


def cmd_evaluate(config: SimConfig) -> None:
    import numpy as np
    import torch

    from .model.training import Trainer

    trainer = Trainer(config)
    trainer.load_best()
    trainer.model.eval()

    n_test = 500
    print(f"\n[Evaluate] Generating {n_test} test disturbances...")
    test_fields, _ = trainer.env.generate_training_data(n_test)
    X = torch.tensor(test_fields, dtype=torch.float32).unsqueeze(1).to(trainer.device)

    with torch.no_grad():
        currents = trainer.model(X)
        coil_fields = torch.einsum("bc,cij->bij", currents, trainer.influence_tensor)
        net = X.squeeze(1) + coil_fields

    mask = trainer.active_mask.cpu()
    for label, field in [("Before correction", X.squeeze(1)), ("After correction", net)]:
        active = field.cpu()[:, mask].numpy()
        stds = np.std(active, axis=1)
        print(f"\n  {label}:")
        print(f"    Mean std:       {np.mean(stds):.2e} T")
        print(f"    Median std:     {np.median(stds):.2e} T")
        print(f"    Worst-case std: {np.max(stds):.2e} T")

    before_stds = np.std(X.squeeze(1).cpu()[:, mask].numpy(), axis=1)
    after_stds = np.std(net.cpu()[:, mask].numpy(), axis=1)
    mean_after = np.mean(after_stds)
    if mean_after > 0:
        print(f"\n  Average improvement factor: {np.mean(before_stds) / mean_after:.1f}x")
    else:
        print("\n  Average improvement factor: inf (residual std is zero)")


def cmd_visualize_coils(config: SimConfig) -> None:
    import matplotlib.pyplot as plt

    from .physics.environment import FieldEnvironment
    from .viz.plots import plot_coil_influence, plot_disturbance_spectrum

    env = FieldEnvironment(config)
    plot_coil_influence(env.coils, save_path="coil_influence.png")
    disturbance = env.disturbance_gen.generate()
    plot_disturbance_spectrum(disturbance, save_path="disturbance_spectrum.png")
    plt.show()


def cmd_fieldmap(config: SimConfig, args) -> None:
    from .calibration import save_field_map, simulated_field_map, uniformity_ppm

    fm = simulated_field_map(
        config,
        add_disturbance=args.add_disturbance,
        disturbance_seed=args.seed,
    )
    save_field_map(args.output, fm)
    ppm = uniformity_ppm(fm)
    print(f"[fieldmap] Wrote {fm.width}x{fm.height} simulation reference -> {args.output}")
    print(
        f"           B0={fm.b0_nominal_tesla:.4g} T | "
        f"active radius={fm.active_radius_mm:.1f} mm | "
        f"uniformity={ppm:.1f} ppm"
    )
    print(
        "           Use it via config: calibration.reference_map_path: "
        f"{args.output}"
    )


def cmd_dataset(config: SimConfig, args) -> None:
    from .data.dataset import build_dataset

    num_samples = args.num_samples or config.training.num_samples
    ds = build_dataset(
        config,
        num_samples=num_samples,
        cache_dir=args.cache_dir,
        force_rebuild=args.force_rebuild,
    )
    print(f"[dataset] Built dataset with {len(ds)} samples -> {args.cache_dir}/")


def cmd_export(config: SimConfig, args) -> None:
    from .export import export_model

    result = export_model(
        config,
        output_path=args.output,
        checkpoint_path=args.checkpoint,
        opset_version=args.opset,
    )
    print(f"[export] ONNX model written to {result.path}")
    print(
        f"         arch={result.arch} | grid={result.grid_size} | "
        f"coils={result.num_coils} | opset={result.opset}"
    )


def cmd_serve(loaded: LoadedConfig, args) -> None:
    """Start the API server with the settings this command resolved."""
    try:
        import uvicorn

        from .api import server
        from .api.checkpoint import CheckpointError
    except ImportError as exc:
        raise SystemExit(
            "The inference server requires the optional api dependencies "
            '(fastapi + uvicorn). Install them with: pip install -e ".[api]"'
        ) from exc

    try:
        settings = server.ServerSettings.resolve(
            loaded=loaded,
            checkpoint_path=args.checkpoint,
            allow_untrained=True if args.allow_untrained else None,
        )
        # Build once here so that a checkpoint that does not fit the
        # configuration is one clear line, not an ASGI startup traceback.
        prebuilt = server.build_state(settings)
    except (ConfigError, CheckpointError) as exc:
        raise SystemExit(f"nv-maser: cannot start the server: {exc}") from exc

    server.configure(settings, prebuilt=prebuilt)
    try:
        uvicorn.run(
            "nv_maser.api.server:app",
            host=args.host,
            port=args.port,
            reload=False,
        )
    finally:
        server.configure(None)


def cmd_config(loaded: LoadedConfig | None, args) -> None:
    """Print the effective configuration, or the annotated defaults."""
    from .config_loader import dump_config_yaml, render_default_yaml

    if loaded is None:
        text = render_default_yaml()
    else:
        header = ["# Effective configuration (defaults < file < environment < flags)."]
        if loaded.origins:
            header.append("# Set explicitly:")
            header.extend(
                f"#   {key}  <-  {origin}"
                for key, origin in sorted(loaded.origins.items())
            )
        else:
            header.append("# Nothing is set explicitly: these are the built-in defaults.")
        text = "\n".join(header) + "\n" + dump_config_yaml(loaded.config)

    if args.output:
        # Written here, not through shell redirection: the file must be UTF-8
        # with LF endings on every platform.
        with open(args.output, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        print(f"[config] Wrote {args.output}")
    else:
        sys.stdout.write(text)


def _add_global_flags(parser: argparse.ArgumentParser, *, on_subcommand: bool) -> None:
    """Flags accepted before and after the command.

    On a subcommand the default is SUPPRESS, so a flag given before the
    command survives unless it is repeated after it.
    """
    default: Any = argparse.SUPPRESS if on_subcommand else None
    parser.add_argument(
        "--config",
        type=str,
        default=default,
        metavar="PATH",
        help=(
            "YAML file with the settings to change "
            f"(default: the {ENV_CONFIG_FILE} variable, else none)"
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default=default,
        metavar="{auto,cpu,cuda,cuda:N,mps}",
        help="Torch device (default: the configured one, 'auto' unless changed)",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=default,
        choices=[arch.value for arch in ModelArchitecture],
        help="Controller architecture (default: the configured one)",
    )
    parser.add_argument(
        "--epochs", type=int, default=default, help="Training epochs"
    )
    parser.add_argument(
        "--samples", type=int, default=default, help="Training samples to generate"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nv-maser",
        description="NV Maser Digital Twin",
        epilog=(
            "Settings, lowest to highest precedence: built-in defaults; the "
            f"--config file (or {ENV_CONFIG_FILE}); environment variables "
            f"{ENV_OVERRIDE_PREFIX}<SECTION>__<KEY>; command-line flags. "
            "'nv-maser config' prints the result."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    _add_global_flags(parser, on_subcommand=False)

    subparsers = parser.add_subparsers(dest="command", required=True)

    def subcommand(name: str, **kwargs: Any) -> argparse.ArgumentParser:
        sub = subparsers.add_parser(name, **kwargs)
        _add_global_flags(sub, on_subcommand=True)
        return sub

    subcommand("train", help="Train the shimming controller")
    subcommand("demo", help="Run the real-time dashboard")
    subcommand("evaluate", help="Evaluate on test disturbances")
    subcommand("visualize-coils", help="Plot coil influence matrix")

    dataset_parser = subcommand("dataset", help="Build and cache training dataset")
    dataset_parser.add_argument("--num-samples", type=int, default=None,
                                 help="Number of samples (overrides config)")
    dataset_parser.add_argument("--cache-dir", type=str, default="dataset_cache",
                                 help="Directory for cached .npz files")
    dataset_parser.add_argument("--force-rebuild", action="store_true",
                                 help="Ignore cache and rebuild from scratch")

    fieldmap_parser = subcommand(
        "fieldmap",
        help="Export the simulated B0 field as a FieldMap .npz (hardware commissioning reference)",
    )
    fieldmap_parser.add_argument(
        "--output", type=str, default="field_map.npz",
        help="Output .npz path (default: field_map.npz)"
    )
    fieldmap_parser.add_argument(
        "--add-disturbance", action="store_true",
        help="Superimpose one synthetic disturbance sample"
    )
    fieldmap_parser.add_argument(
        "--seed", type=int, default=None,
        help="Disturbance seed (with --add-disturbance)"
    )

    serve_parser = subcommand("serve", help="Launch FastAPI inference server")
    serve_parser.add_argument(
        "--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)"
    )
    serve_parser.add_argument(
        "--port", type=int, default=8000, help="Bind port (default: 8000)"
    )
    serve_parser.add_argument(
        "--checkpoint", type=str, default=None, metavar="PATH",
        help=(
            "Checkpoint to serve; it must exist "
            "(default: NV_MASER_CHECKPOINT, else <training.checkpoint_dir>/best.pt)"
        ),
    )
    serve_parser.add_argument(
        "--allow-untrained", action="store_true",
        help=(
            "Answer /shim from random weights when no checkpoint is loaded "
            "(testing only; default: refuse with 503)"
        ),
    )

    export_parser = subcommand("export", help="Export model to ONNX")
    export_parser.add_argument(
        "--output", type=str, default="checkpoints/model.onnx",
        help="Output .onnx path"
    )
    export_parser.add_argument(
        "--checkpoint", type=str, default="checkpoints/best.pt",
        help="Checkpoint to load (skipped if missing)"
    )
    export_parser.add_argument(
        "--opset", type=int, default=17,
        help="ONNX opset version"
    )

    config_parser = subcommand(
        "config",
        help="Print the effective configuration, or every default with its description",
    )
    config_parser.add_argument(
        "--defaults", action="store_true",
        help="Print every setting with its built-in default (the content of config/default.yaml)",
    )
    config_parser.add_argument(
        "--output", type=str, default=None, metavar="PATH",
        help="Write to PATH as UTF-8 with LF endings instead of printing",
    )
    return parser


def _cli_overrides(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, str]]:
    """The settings changed by flags that were actually given."""
    overrides: dict[str, Any] = {}
    origins: dict[str, str] = {}
    flags = (
        ("device", "--device", args.device),
        ("model.architecture", "--arch", args.arch),
        ("training.epochs", "--epochs", args.epochs),
        ("training.num_samples", "--samples", args.samples),
    )
    for dotted, flag, value in flags:
        if value is None:
            continue
        *sections, key = dotted.split(".")
        node = overrides
        for section in sections:
            node = node.setdefault(section, {})
        node[key] = value
        origins[dotted] = flag
    return overrides, origins


def _make_streams_safe() -> None:
    """Never let a character the console cannot encode abort a command.

    A Windows pipe or redirected file uses the ANSI code page, where printing
    a status line with an arrow or a Greek letter raises UnicodeEncodeError
    after the work is done. Such characters are written as escapes instead.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(errors="backslashreplace")
            except (ValueError, OSError):  # stream already closed or detached
                pass


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    _make_streams_safe()

    if args.command == "config" and args.defaults:
        cmd_config(None, args)
        return

    cli_overrides, cli_origins = _cli_overrides(args)
    try:
        loaded = load_config(
            args.config, cli_overrides=cli_overrides, cli_origins=cli_origins
        )
    except ConfigError as exc:
        print(f"nv-maser: configuration error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    config = loaded.config

    if args.command == "config":
        cmd_config(loaded, args)
    elif args.command == "dataset":
        cmd_dataset(config, args)
    elif args.command == "fieldmap":
        cmd_fieldmap(config, args)
    elif args.command == "export":
        cmd_export(config, args)
    elif args.command == "serve":
        cmd_serve(loaded, args)
    else:
        commands = {
            "train": cmd_train,
            "demo": cmd_demo,
            "evaluate": cmd_evaluate,
            "visualize-coils": cmd_visualize_coils,
        }
        commands[args.command](config)


if __name__ == "__main__":
    main()
