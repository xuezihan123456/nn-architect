# nn-architect-cli

Local compilation helper for [NN-Architect](https://github.com/nn-architect/nn-architect).
Loads `NetworkGraph` JSON exported from the browser app and compiles it to ONNX
(and optionally CoreML / TFLite / TensorRT / OpenVINO).

## Install

The base package only depends on PyTorch + numpy + typer:

```bash
pip install nn-architect-cli
```

Install extras for the target runtime you need:

```bash
pip install "nn-architect-cli[onnx]"
pip install "nn-architect-cli[coreml]"
pip install "nn-architect-cli[tflite]"
pip install "nn-architect-cli[openvino]"
pip install "nn-architect-cli[tensorrt]"
pip install "nn-architect-cli[all]"
```

> CoreML compilation requires macOS. TFLite/OpenVINO/TensorRT have their own
> system prerequisites — see each vendor's documentation.

## Usage

```bash
# Inspect a graph
nna inspect model.json

# Export to ONNX (default opset 17)
nna export model.json --target onnx -o model.onnx

# Other targets (require extras)
nna export model.json --target coreml -o model.mlpackage
nna export model.json --target tflite -o model.tflite
nna export model.json --target openvino -o model_openvino/
nna export model.json --target tensorrt -o model.plan

# Check which compilers are usable in the current environment
nna check
```

The `model.json` file must follow the NetworkGraph schema produced by the
NN-Architect web app (`File → Export → JSON`).

## Supported layer types (builder)

The PyTorch builder currently supports the following layer types — anything
else raises `NotImplementedError` with the offending type name:

- `Conv2d`
- `Linear`
- `ReLU`
- `BatchNorm2d`
- `MaxPool2d`
- `AdaptiveAvgPool2d`
- `Flatten`
- `Dropout`

More layer types will follow as edge-deployment coverage expands.

## Development

```bash
pip install -e ".[dev,onnx]"
pytest
```
