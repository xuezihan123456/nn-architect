# NN-Architect CLI user guide

The Phase 4 edge compiler uses a local Python CLI. The browser exports `model.json`; the CLI compiles it with SDKs installed on the user's machine.

## Install

```bash
pip install nn-architect-cli[onnx]
```

Target extras:

```bash
pip install nn-architect-cli[coreml]
pip install nn-architect-cli[tflite]
pip install nn-architect-cli[tensorrt]
pip install nn-architect-cli[openvino]
```

## Check environment

```bash
nn-architect-cli check
```

The command reports missing packages and the exact extra to install.

## Compile

```bash
nn-architect-cli compile --target onnx --input model.json --output model.onnx
nn-architect-cli compile --target coreml --input model.json --output model.mlmodel --quantize fp16
nn-architect-cli compile --target tflite --input model.json --output model.tflite --quantize int8
nn-architect-cli compile --target tensorrt --input model.json --output model.engine
nn-architect-cli compile --target openvino --input model.json --output model.xml
```

Use `--dry-run` to validate a JSON export without invoking target SDKs.

```bash
nn-architect-cli compile --target onnx --input model.json --output model.onnx --dry-run
```

## Platform notes

- CoreML requires macOS and `coremltools`.
- TFLite requires TensorFlow.
- TensorRT requires NVIDIA TensorRT SDK and `trtexec` on `PATH`.
- OpenVINO requires OpenVINO Python packages and runtime support.
- INT8 quantization may require calibration data for production-quality accuracy.
