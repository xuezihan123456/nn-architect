from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from nn_architect_cli.cli import TARGET_DEPENDENCIES, app


runner = CliRunner()


@pytest.fixture()
def graph_path(tmp_path: Path) -> Path:
    path = tmp_path / "graph.json"
    path.write_text(
        json.dumps(
            {
                "version": 2,
                "schema": "nn-architect/network-graph",
                "inputShape": [1, 3, 32, 32],
                "nodes": [
                    {
                        "id": "conv1",
                        "type": "Conv2d",
                        "params": {
                            "in_channels": 3,
                            "out_channels": 8,
                            "kernel_size": 3,
                            "stride": 1,
                            "padding": 1,
                        },
                    }
                ],
                "edges": [],
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("target", sorted(TARGET_DEPENDENCIES))
def test_compile_dry_run_reports_target_plan(graph_path: Path, tmp_path: Path, target: str) -> None:
    output_path = tmp_path / f"model.{target}"

    result = runner.invoke(
        app,
        [
            "compile",
            "--input",
            str(graph_path),
            "--output",
            str(output_path),
            "--target",
            target,
            "--dry-run",
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["target"] == target
    assert payload["nodes"] == 1
    assert payload["output"] == str(output_path)


@pytest.mark.parametrize("target", sorted(TARGET_DEPENDENCIES))
def test_compile_dry_run_accepts_supported_quantize_values(
    graph_path: Path,
    tmp_path: Path,
    target: str,
) -> None:
    output_path = tmp_path / f"quantized.{target}"

    result = runner.invoke(
        app,
        [
            "compile",
            "--input",
            str(graph_path),
            "--output",
            str(output_path),
            "--target",
            target,
            "--quantize",
            "fp16",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["quantize"] == "fp16"


def test_compile_rejects_unknown_target(graph_path: Path, tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "compile",
            "--input",
            str(graph_path),
            "--output",
            str(tmp_path / "model.bin"),
            "--target",
            "edge-tpu",
            "--dry-run",
        ],
    )

    assert result.exit_code != 0
    assert "Unknown target" in result.stdout


def test_check_lists_all_compile_targets() -> None:
    result = runner.invoke(app, ["check"])

    assert result.exit_code == 0
    for target in TARGET_DEPENDENCIES:
        assert f"{target}:" in result.stdout
