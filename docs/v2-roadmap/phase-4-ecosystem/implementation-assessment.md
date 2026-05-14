# Phase 4 implementation assessment

Date: 2026-05-10

This assessment reflects the current repository state before full Phase 4 integration. It is intentionally bounded to the files added in this slice and does not claim v2.0 GA completion.

## Current source inventory

| Area | Present | Missing |
| --- | --- | --- |
| WebGPU backend | `src/runners/onnx-web/opSupport.ts` compatibility matrix, WebGPU capability detection, and pure benchmark comparison helpers. `src/components/BackendComparator.tsx` can render compatibility and run an injected benchmark function. | No real `onnxruntime-web` runner, no ONNX exporter, no session manager, no automatic WASM to WebGPU switch, and no measured speedup evidence. Integration needs `src/runners/onnx-web/deviceInfo.ts`, `session.ts`, package dependencies, and App wiring. |
| Edge export UI/CLI | `src/exporters/jsonExporter.ts` serializes a v2 CLI payload and builds compile commands. `src/components/ExportDialog.tsx` downloads `model.json` and copies commands. `nn-architect-cli/` provides a Typer CLI skeleton with target dispatch and clear dependency errors. | CLI is not published to PyPI, not integrated into the app shell, and real CoreML/TFLite/TensorRT/OpenVINO outputs require platform SDK validation. |
| JAX exporter | `src/exporters/jax.ts` generates Flax code for Conv2d, Linear, BatchNorm2d, ReLU, MultiHeadAttention, and several existing v1 utility layers. | Generated code is not yet exposed in `CodePreview` or export menus. It has string-level tests, not live JAX execution tests. |
| Pixel trace | No implementation in this slice. | Needs receptive-field core logic, `PixelTracePanel`, upload/selection UI, overlay rendering, and Conv2d-chain validation fixtures. |
| Community market | Existing `TemplateMarketplace.tsx` is a local template picker. | Needs backend choice and deployment, auth, upload/download/fork/comment/report flows, moderation, and E2E tests. |

## Bounded implementation plan

1. Wire export UI without changing existing behavior.
   - Add an app-level entry point for `ExportDialog`.
   - Decide whether `CodePreview` grows a JAX tab or whether JAX export lives in a separate export menu.

2. Build the real runner foundation.
   - Add `onnxruntime-web` and an ONNX exporter dependency plan.
   - Implement `src/runners/onnx-web/deviceInfo.ts` and `session.ts`.
   - Use `opSupport.ts` before session creation to warn when WebGPU is likely unsafe.

3. Complete CLI target outputs.
   - Add fixture graphs and at least two tests per target.
   - Run CoreML on macOS, TFLite on Android tooling, TensorRT on NVIDIA hardware, and OpenVINO in an installed runtime.
   - Publish a test build to PyPI only after target-specific compilers produce real artifacts.

4. Add pixel trace as a pure core first.
   - Implement receptive-field math for Conv2d chains.
   - Add panel and overlay only after pure math is tested.

5. Treat community market as a separate product slice.
   - Choose Supabase or Cloudflare D1.
   - Implement schema, auth, moderation, and client data access behind a feature boundary.

## External gates

- WebGPU speedups must be measured on real Chrome/Edge hardware against WASM for ResNet18, MobileNetV3, and ViT-Base.
- CoreML must be deployed to an iPhone 15 Pro through Xcode with numeric tolerance evidence.
- TFLite must run on Pixel 8 through Android Studio.
- TensorRT must run on A100 and show the planned speedup.
- PyPI publish, GitHub release, HuggingFace Space, ProductHunt, videos, and launch posts remain release gates.
