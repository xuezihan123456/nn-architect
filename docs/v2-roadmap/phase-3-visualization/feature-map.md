# Phase 3 — Feature Map 实时预览技术设计

> 实现方向 5B：上传一张图，每层都显示 feature map / attention map

## 1. 目标

让用户看到"网络在每一层在做什么"。不是抽象的 shape 数字，而是真实的可视化激活。

**用户旅程**：
1. 用户在画布上有一个 ResNet 网络
2. 点击 header "上传图片"按钮，选一张猫的图
3. 每个 Conv 层下方显示 16-32 个 feature map 缩略图
4. 点击缩略图放大
5. 点击 MultiHeadAttention 层 → 显示 attention heatmap

## 2. 技术依赖

- Phase 1 的 `runners/onnx-web` 中的 `inferenceWithCapture()`
- Canvas 2D API（绘制 feature map）
- `colormap` 库或自实现（jet/viridis 配色）

## 3. 模块结构

```
src/components/FeatureMapPanel/
├── index.tsx                 # 主面板（侧边栏）
├── ImageUploader.tsx         # 图片上传 + 预处理
├── FeatureMapGrid.tsx        # 单层的多个 feature map 网格
├── FeatureMapTile.tsx        # 单个 feature map 缩略图
├── AttentionHeatmap.tsx      # MultiHeadAttention 专用可视化
├── ColorMaps.ts              # jet/viridis 等配色
├── tensorToCanvas.ts         # Float32Array → Canvas 渲染
└── featureMap.test.ts
```

## 4. 工作流

```
[1] 用户上传图片
   │
   ▼
[2] 预处理：resize 到 inputShape + 归一化
   │   const input = await preprocessImage(file, inputShape);
   │
   ▼
[3] 调用 runner 的 inferenceWithCapture
   │   const result = await onnxWebRunner.inferenceWithCapture(graph, {
   │     captureLayerIds: visibleLayers,
   │     inputData: input,
   │   });
   │
   ▼
[4] 接收每层激活：Map<nodeId, Float32Array>
   │
   ▼
[5] 对每个激活 → Canvas 绘制
   │   - Conv2d 输出 [B, C, H, W] → 切成 C 张 H×W 灰度图
   │   - Linear 输出 [B, F] → 1D 条形图
   │   - Attention → 二维热图
   │
   ▼
[6] 显示在右侧面板，每层一个网格
```

## 5. 图片预处理

```typescript
// src/components/FeatureMapPanel/preprocess.ts
export async function preprocessImage(
  file: File,
  targetShape: number[]
): Promise<Float32Array> {
  const [_, c, h, w] = targetShape;

  // 1. 加载到 Image
  const img = new Image();
  img.src = URL.createObjectURL(file);
  await new Promise(resolve => { img.onload = resolve; });

  // 2. resize 到目标尺寸
  const canvas = new OffscreenCanvas(w, h);
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(img, 0, 0, w, h);
  const imageData = ctx.getImageData(0, 0, w, h);

  // 3. 转为 Float32Array，按 [C, H, W] 排列
  const data = new Float32Array(c * h * w);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const pixelIdx = (y * w + x) * 4;
      const r = imageData.data[pixelIdx] / 255;
      const g = imageData.data[pixelIdx + 1] / 255;
      const b = imageData.data[pixelIdx + 2] / 255;

      // ImageNet 归一化
      data[0 * h * w + y * w + x] = (r - 0.485) / 0.229;
      data[1 * h * w + y * w + x] = (g - 0.456) / 0.224;
      data[2 * h * w + y * w + x] = (b - 0.406) / 0.225;
    }
  }

  return data;
}
```

## 6. 激活可视化

### 6.1 Conv2d / 卷积层

```typescript
// src/components/FeatureMapPanel/tensorToCanvas.ts
export function activationToCanvas(
  activation: Float32Array,
  shape: number[],
  channelIdx: number,
  colormap: ColorMapName = "viridis"
): HTMLCanvasElement {
  const [, c, h, w] = shape;
  if (channelIdx >= c) throw new Error("Invalid channel");

  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d")!;
  const imageData = ctx.createImageData(w, h);

  // 提取该通道的二维数组
  const start = channelIdx * h * w;
  const channel = activation.slice(start, start + h * w);

  // 归一化到 [0, 1]
  let min = Infinity, max = -Infinity;
  for (const v of channel) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const range = max - min || 1;

  // 应用 colormap
  for (let i = 0; i < channel.length; i++) {
    const normalized = (channel[i] - min) / range;
    const [r, g, b] = applyColormap(normalized, colormap);
    imageData.data[i * 4] = r;
    imageData.data[i * 4 + 1] = g;
    imageData.data[i * 4 + 2] = b;
    imageData.data[i * 4 + 3] = 255;
  }

  ctx.putImageData(imageData, 0, 0);
  return canvas;
}
```

### 6.2 颜色映射（viridis）

```typescript
// src/components/FeatureMapPanel/ColorMaps.ts
export type ColorMapName = "viridis" | "jet" | "gray" | "hot";

const VIRIDIS_LUT: Array<[number, number, number]> = [
  [68, 1, 84],
  [72, 35, 116],
  // ... 256 个颜色查表
];

export function applyColormap(
  value: number,
  name: ColorMapName
): [number, number, number] {
  const lut = name === "viridis" ? VIRIDIS_LUT : /* others */ VIRIDIS_LUT;
  const idx = Math.floor(Math.max(0, Math.min(1, value)) * (lut.length - 1));
  return lut[idx];
}
```

### 6.3 Attention 热图

```typescript
// src/components/FeatureMapPanel/AttentionHeatmap.tsx
export function AttentionHeatmap({ attention }: { attention: Float32Array }) {
  // attention shape: [batch, num_heads, seq_len, seq_len]
  // 平均所有 head，得到 [seq_len, seq_len]
  const seq = Math.sqrt(attention.length);
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const ctx = canvas.current!.getContext("2d")!;
    // 用 jet colormap 绘制热图
    // ...
  }, [attention]);

  return <canvas ref={canvas} width={seq * 4} height={seq * 4} />;
}
```

## 7. UI 设计

```
┌─────────────────────────────────────────┐
│  Feature Map 预览       [×]              │
├─────────────────────────────────────────┤
│  📷 [上传图片] cat.jpg ✓                │
│                                          │
│  Layer: conv1 (Conv2d)                  │
│  Output: [1, 64, 112, 112]              │
│  ┌────┬────┬────┬────┐                  │
│  │ □  │ □  │ □  │ □  │ ... 64 个       │
│  ├────┼────┼────┼────┤                  │
│  │ □  │ □  │ □  │ □  │                  │
│  └────┴────┴────┴────┘                  │
│  [显示更多]                              │
│                                          │
│  Layer: relu1 (ReLU)                    │
│  ... 同样                                │
│                                          │
│  Layer: attention1 (MultiHeadAttention) │
│  [Attention Heatmap 8 heads × 64×64]    │
│                                          │
└─────────────────────────────────────────┘
```

## 8. 性能优化

挑战：ResNet18 有 70+ 层，每层可能有几百个 feature map → 几万个小 canvas。

优化策略：
1. **虚拟滚动**（react-window）：只渲染可见的层
2. **延迟运行**：只为当前画布上选中的几层运行 inferenceWithCapture
3. **缓存**：同一张图 + 同一网络 → 缓存激活
4. **缩略图复用**：每层只显示 16 个 feature map（默认），点"展开"才全部显示
5. **降采样**：H, W > 64 时缩到 64×64 显示

## 9. 测试

```typescript
describe("FeatureMap", () => {
  it("preprocesses image to correct tensor shape", async () => {
    const file = new File([await readBinary("cat.jpg")], "cat.jpg");
    const tensor = await preprocessImage(file, [1, 3, 224, 224]);
    expect(tensor.length).toBe(3 * 224 * 224);
  });

  it("renders Conv2d activation to canvas", () => {
    const activation = new Float32Array(1 * 16 * 32 * 32);
    const canvas = activationToCanvas(activation, [1, 16, 32, 32], 0, "viridis");
    expect(canvas.width).toBe(32);
    expect(canvas.height).toBe(32);
  });

  it("normalizes activation correctly", () => { ... });

  it("handles attention shape", () => { ... });

  it("integrates with runner", async () => {
    const graph = buildSimpleConvGraph();
    const file = await loadFixtureImage("cat.jpg");
    const result = await onnxWebRunner.inferenceWithCapture(graph, {
      captureLayerIds: graph.nodes.map(n => n.id),
      inputData: await preprocessImage(file, graph.inputShape),
    });
    expect(result.intermediateActivations?.size).toBe(graph.nodes.length);
  });
});
```

## 10. 性能预算

| 操作 | 目标 |
|---|---|
| 图片预处理 | < 50ms |
| 单层 Conv2d 激活渲染（64 通道） | < 200ms |
| 整网 ResNet18 全部 feature map | < 2s |
| 滚动浏览 | 60fps |

## 11. 文件清单

- `src/components/FeatureMapPanel/index.tsx`
- `src/components/FeatureMapPanel/ImageUploader.tsx`
- `src/components/FeatureMapPanel/FeatureMapGrid.tsx`
- `src/components/FeatureMapPanel/FeatureMapTile.tsx`
- `src/components/FeatureMapPanel/AttentionHeatmap.tsx`
- `src/components/FeatureMapPanel/ColorMaps.ts`
- `src/components/FeatureMapPanel/tensorToCanvas.ts`
- `src/components/FeatureMapPanel/preprocess.ts`
- `src/components/FeatureMapPanel/featureMap.test.ts`
- `tests/fixtures/images/cat.jpg`、`dog.jpg` 等
