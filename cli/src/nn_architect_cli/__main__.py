# -*- coding: utf-8 -*-
"""Typer entry-point for the nn-architect-cli."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .ir import load_graph

app = typer.Typer(
    add_completion=False,
    help="Compile NN-Architect NetworkGraph JSON to ONNX and edge runtimes.",
)
console = Console()

# Supported compilation targets. The value is the compilers submodule name.
TARGETS: dict[str, str] = {
    "onnx": "onnx",
    "coreml": "coreml",
    "tflite": "tflite",
    "tensorrt": "tensorrt",
    "openvino": "openvino",
}


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"nn-architect-cli {__version__}")
        raise typer.Exit()


@app.callback()
def main_callback(
    version: Optional[bool] = typer.Option(
        None,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show version and exit.",
    ),
) -> None:
    """Root callback for global flags."""
    # No global side effects yet.
    return None


@app.command()
def export(
    model: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help="Path to the NetworkGraph JSON exported from NN-Architect.",
    ),
    target: str = typer.Option(
        "onnx",
        "--target",
        "-t",
        help="Compilation target: onnx | coreml | tflite | tensorrt | openvino",
    ),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        help="Output file path. For openvino this is treated as a directory.",
    ),
    opset: int = typer.Option(17, "--opset", help="ONNX opset version (onnx target)."),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Build the PyTorch model but skip compilation.",
    ),
) -> None:
    """Compile a NetworkGraph JSON file to the requested runtime format."""
    if target not in TARGETS:
        console.print(f"[red]Unknown target:[/red] {target}")
        console.print(f"Supported targets: {', '.join(sorted(TARGETS))}")
        raise typer.Exit(2)

    console.print(f"[bold]Loading graph[/bold] {model}")
    graph = load_graph(model)
    console.print(
        f"  nodes={len(graph.nodes)} edges={len(graph.edges)} "
        f"inputShape={graph.input_shape}"
    )

    from .builder import build_pytorch_model

    pytorch_model = build_pytorch_model(graph)
    console.print(
        f"[bold]Built PyTorch model[/bold] params="
        f"{sum(p.numel() for p in pytorch_model.parameters())}"
    )

    if dry_run:
        console.print("[yellow]Dry run: skipping compilation step.[/yellow]")
        return

    module_name = f".compilers.{TARGETS[target]}"
    compilers_module = importlib.import_module(module_name, package=__package__)

    if target == "onnx":
        compilers_module.compile_onnx(
            pytorch_model, tuple(graph.input_shape), output, opset=opset
        )
    elif target == "coreml":
        compilers_module.compile_coreml(
            pytorch_model, tuple(graph.input_shape), output
        )
    elif target == "tflite":
        compilers_module.compile_tflite(
            pytorch_model, tuple(graph.input_shape), output
        )
    elif target == "tensorrt":
        compilers_module.compile_tensorrt(
            pytorch_model, tuple(graph.input_shape), output
        )
    elif target == "openvino":
        compilers_module.compile_openvino(
            pytorch_model, tuple(graph.input_shape), output
        )

    console.print(f"[green]Wrote[/green] {output}")


@app.command()
def inspect(
    model: Path = typer.Argument(..., exists=True, readable=True),
) -> None:
    """Print a human-readable summary of a NetworkGraph JSON file."""
    graph = load_graph(model)
    table = Table(title=str(model))
    table.add_column("#", justify="right")
    table.add_column("id")
    table.add_column("type")
    table.add_column("params")
    for idx, node in enumerate(graph.nodes):
        table.add_row(str(idx), node.id, node.type, str(node.params))
    console.print(table)
    console.print(f"inputShape = {graph.input_shape}")
    console.print(f"edges = {len(graph.edges)}")


@app.command()
def check() -> None:
    """Probe which compilation backends are importable in this environment."""
    table = Table(title="nn-architect-cli backends")
    table.add_column("target")
    table.add_column("module")
    table.add_column("status")

    probes = [
        ("onnx", "onnx"),
        ("coreml", "coremltools"),
        ("tflite", "tensorflow"),
        ("tensorrt", "tensorrt"),
        ("openvino", "openvino"),
    ]
    for name, mod in probes:
        try:
            importlib.import_module(mod)
            status = "[green]available[/green]"
        except Exception as exc:  # noqa: BLE001 - we want any import failure
            status = f"[yellow]missing[/yellow] ({exc.__class__.__name__})"
        table.add_row(name, mod, status)

    console.print(table)


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
