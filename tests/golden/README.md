# Golden Fixtures

End-to-end shape-propagation fixtures for well-known neural network architectures.
Each fixture is a `NetworkGraph` serialized to JSON; the golden test runs
`recalcGraphShapes` and asserts that every node's `outputShape` matches the
hand-computed expected value in `expectedShapes.json`.

## Layout

```
tests/golden/
  fixtures/
    mlp-mnist.json      # Linear -> ReLU stack
    lenet5.json         # Conv -> Pool -> Conv -> Pool -> Flatten -> FC
    resnet-block.json   # DAG: Split -> conv chain + identity -> Merge(add)
    vit-tiny.json       # Patchify Conv -> Flatten -> Linear -> MHA -> Linear
    simple-cnn.json     # Conv -> ReLU -> Pool -> Flatten -> Linear
  expectedShapes.json   # { fixtureName: { nodeId: [shape] } }
  golden.test.ts        # Vitest: shape propagation + JSON round-trip
  README.md
```

## Running

```bash
npm run test:golden
```

The script runs `vitest run tests/golden`. Each fixture produces two tests:
one for shape propagation, one for JSON round-trip equivalence.

## Adding a new fixture

1. Create `fixtures/<name>.json`. Fields:
   - `name`, `description`: human-readable metadata
   - `inputShape`: number array. Conv/Pool layers require a 4D tensor
     `[B, C, H, W]`. Linear and 1D layers accept any rank where the last
     dim matches `in_features` / `input_size`.
   - `nodes`: array of `NetworkNode`. Use `inputShape: null`, `outputShape: null`,
     and any `position`; the test will compute shapes from scratch.
   - `edges`: array of `NetworkEdge`. Leave empty for purely linear graphs
     (the calculator falls back to sequential propagation).
2. Add an entry in `expectedShapes.json` keyed by the fixture name, mapping
   each node `id` to its expected `outputShape`.
3. Import the JSON file in `golden.test.ts` and register it in `FIXTURES`.

Keep each fixture below ~100 lines; large architectures should be expressed
as smaller representative blocks (e.g. a single ResNet basic block rather
than the full backbone).

## Computing expected shapes

Formulas live in `src/utils/shapeCalculator.ts`. Quick reference:

- `Conv2d`: `H_out = floor((H_in + 2*padding - kernel_size) / stride) + 1`
- `MaxPool2d` / `AvgPool2d`: same formula as Conv2d
- `Linear`: replaces the last dim with `out_features`
- `Flatten(start_dim, end_dim)`: collapses dims `[start_dim, end_dim]` into one;
  negative indices follow PyTorch semantics (`-1` = last)
- `BatchNorm2d` / `GroupNorm` / `LayerNorm` / activations / `Dropout`:
  shape unchanged
- `MultiHeadAttention`: expects 3D input `[B, seq, embed_dim]`; output identical
- `Split`: pass-through; the multi-output behavior is encoded in edges
- `Merge(add)`: pass-through when all inputs share the same shape
- `Merge(concat, dim)`: sums the chosen dim across inputs

## Quirks worth knowing

- **The renderer plugin shadows `node:fs` in vitest.** The project ships with
  `vite-plugin-electron-renderer`, which intercepts Node built-ins and breaks
  `readFileSync` inside test files. The golden suite therefore imports
  fixtures as JSON modules (`import x from "./fixtures/x.json"`) instead of
  reading them off disk at runtime.
- **`MultiHeadAttention` requires rank 3.** When chaining a `Flatten`
  into MHA, make sure the flattened tensor still has three dimensions
  `[B, seq, embed_dim]`. The `vit-tiny` fixture uses `Flatten(start_dim=2,
  end_dim=-1)` on `[1, 64, 4, 4]` to produce `[1, 64, 16]`, then a
  `Linear(16 -> 64)` to land at `[1, 64, 64]` so MHA's `embed_dim=64` lines up.
- **`Merge` shape inference depends on edge wiring.** In linear mode
  (`edges: []`) Merge degenerates to pass-through. To exercise the DAG path
  the fixture must declare edges with two or more sources targeting the
  Merge node (see `resnet-block.json`).
- **Conv/Pool inputs must include a batch dim.** Even a "[C, H, W]" input
  must be expressed as `[1, C, H, W]`; the calculator asserts rank 4 for
  `Conv2d` and friends.
- **Linear accepts arbitrary leading dims.** The fixture `mlp-mnist` uses
  `[1, 784]` so downstream Linear outputs read as `[1, out_features]`.
