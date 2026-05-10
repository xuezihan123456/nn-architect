from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from .loaders.from_json import normalize_graph
from .utils import MissingDependencyError, summarize_missing, validate_quantize

app = typer.Typer(help="Compile NN-Architect model JSON for edge targets.")

TARGET_DEPENDENCIES: dict[str, list[tuple[str, str]]] = {
    "coreml": [
        ("torch", "pip install nn-architect-cli[coreml]"),
        ("coremltools", "pip install nn-architect-cli[coreml]"),
    ],
    "tflite": [("tensorflow", "pip install nn-architect-cli[tflite]")],
    "tensorrt": [
        ("torch", "pip install nn-architect-cli[tensorrt]"),
        ("onnx", "pip install nn-architect-cli[tensorrt]"),
    ],
    "openvino": [
        ("torch", "pip install nn-architect-cli[openvino]"),
        ("onnx", "pip install nn-architect-cli[openvino]"),
        ("openvino", "pip install nn-architect-cli[openvino]"),
    ],
    "onnx": [
        ("torch", "pip install nn-architect-cli[onnx]"),
        ("onnx", "pip install nn-architect-cli[onnx]"),
    ],
}


def _load_graph(input_path: Path) -> dict:
    try:
        graph = json.loads(input_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise typer.BadParameter(f"Invalid JSON: {exc}") from exc
    normalize_graph(graph)
    return graph


@app.command()
def check() -> None:
    """List targets and dependency status."""
    for target, modules in TARGET_DEPENDENCIES.items():
        missing = summarize_missing(modules)
        if missing:
            typer.echo(f"{target}: missing")
            for item in missing:
                typer.echo(f"  - {item}")
        else:
            typer.echo(f"{target}: ready")


@app.command()
def compile(
    input: Path = typer.Option(..., "--input", "-i", help="NN-Architect model JSON."),
    output: Path = typer.Option(..., "--output", "-o", help="Output model path."),
    target: str = typer.Option(..., "--target", "-t", help="coreml, tflite, tensorrt, openvino, or onnx."),
    quantize: Optional[str] = typer.Option(None, "--quantize", help="none, fp16, or int8."),
    opset: int = typer.Option(17, "--opset", help="ONNX opset for ONNX-based targets."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate JSON and print the planned compile action."),
) -> None:
    """Compile model JSON to an edge deployment target."""
    target = target.lower()
    if target not in TARGET_DEPENDENCIES:
        raise typer.BadParameter(f"Unknown target '{target}'. Expected one of: {', '.join(TARGET_DEPENDENCIES)}")

    try:
        quantize = validate_quantize(quantize)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    graph = _load_graph(input)
    if dry_run:
        typer.echo(json.dumps({
            "target": target,
            "input": str(input),
            "output": str(output),
            "quantize": quantize,
            "opset": opset,
            "nodes": len(graph.get("nodes", [])),
        }, indent=2))
        return

    try:
        if target == "coreml":
            from .compilers.coreml import compile_coreml
            compile_coreml(graph, output, quantize=quantize)
        elif target == "tflite":
            from .compilers.tflite import compile_tflite
            compile_tflite(graph, output, quantize=quantize)
        elif target == "tensorrt":
            from .compilers.tensorrt import compile_tensorrt
            compile_tensorrt(graph, output, opset=opset)
        elif target == "openvino":
            from .compilers.openvino import compile_openvino
            compile_openvino(graph, output, opset=opset)
        elif target == "onnx":
            from .compilers.onnx import compile_onnx
            compile_onnx(graph, output, opset=opset)
    except MissingDependencyError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc

    typer.echo(f"Generated {output} ({output.stat().st_size} bytes)")


if __name__ == "__main__":
    app()
