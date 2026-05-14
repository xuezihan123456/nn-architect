# NN-Architect CLI

Local compiler bridge for NN-Architect `model.json` exports.

```bash
pip install nn-architect-cli[onnx]
nn-architect-cli compile --target onnx --input model.json --output model.onnx
```

Target-specific SDKs are optional extras. Missing dependencies are reported with the exact install command to run.
