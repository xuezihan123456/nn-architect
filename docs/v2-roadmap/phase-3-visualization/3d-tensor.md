# Phase 3 — 3D 张量立方体技术设计

> 实现方向 5A：把每个张量画成真实大小的 3D 立方体

## 1. 目标

把 v1 的 2D DAG 视图升级为震撼的 3D 视图：每个张量画成 C×H×W 立方体，数据流粒子在层间流动。

**视觉效果**：
- ResNet18 → 一条由 72 个发光立方体组成的"管道"
- 输入侧大（224×224）→ 中间小（7×7）→ 输出端线性
- 立方体颜色按层类型（Conv 蓝、Linear 紫、ReLU 黄等）
- 鼠标悬停高亮 + 显示 tooltip
- 旋转 / 缩放 / 平移自由

## 2. 技术栈

| 库 | 版本 | 用途 |
|---|---|---|
| `three` | ^0.160 | 3D 渲染核心 |
| `@react-three/fiber` | ^8.15 | React 包装 |
| `@react-three/drei` | ^9.96 | OrbitControls / Text / 工具组件 |
| `@react-three/postprocessing` | ^2.16 | 后处理（光晕） |

## 3. 模块结构

```
src/components/TensorCube3D/
├── index.tsx                # 主入口（Canvas + Scene）
├── Scene.tsx                # 场景容器
├── TensorBlock.tsx          # 单个张量立方体
├── DataFlowParticles.tsx    # 数据流粒子系统
├── LayoutEngine.ts          # 节点布局算法
├── ColorScheme.ts           # 颜色映射
├── LODController.ts         # LOD 管理
├── HoverInfo.tsx            # 悬停信息卡
└── tensorCube.test.ts
```

## 4. 立方体表示

### 4.1 尺寸映射

把张量 `[B, C, H, W]` 映射到立方体尺寸：

```typescript
// src/components/TensorCube3D/LayoutEngine.ts
export function shapeToBoxSize(shape: number[]): [number, number, number] {
  // 4D 张量：[B, C, H, W] → 立方体宽高深
  if (shape.length === 4) {
    const [, c, h, w] = shape;
    // 用对数缩放避免极端尺寸
    const sizeX = Math.log2(Math.max(w, 1)) + 1;       // 横向 = W
    const sizeY = Math.log2(Math.max(h, 1)) + 1;       // 纵向 = H
    const sizeZ = Math.log2(Math.max(c, 1)) * 0.5 + 1; // 深度 = C
    return [sizeX, sizeY, sizeZ];
  }

  // 3D 张量（Transformer）：[B, seq, dim]
  if (shape.length === 3) {
    const [, seq, dim] = shape;
    return [
      Math.log2(seq) + 1,
      Math.log2(dim) * 0.5 + 1,
      0.5,
    ];
  }

  // 2D：[B, features]
  if (shape.length === 2) {
    const dim = shape[1];
    return [Math.log2(dim) + 1, 0.5, 0.5];
  }

  return [1, 1, 1];
}
```

### 4.2 着色方案

```typescript
// src/components/TensorCube3D/ColorScheme.ts
export const LAYER_COLORS: Record<LayerType, string> = {
  Conv2d: "#00f5ff",            // 青色
  ConvTranspose2d: "#00aacc",
  Linear: "#bf00ff",            // 紫色
  ReLU: "#ffd700",              // 金黄
  GELU: "#ff8800",
  SiLU: "#ff6600",
  BatchNorm2d: "#00ff88",       // 绿色
  LayerNorm: "#33ff99",
  GroupNorm: "#66ffaa",
  MaxPool2d: "#ff4488",         // 粉红
  AvgPool2d: "#ff66aa",
  AdaptiveAvgPool2d: "#ff88cc",
  Flatten: "#888888",           // 灰色
  Reshape: "#aaaaaa",
  Dropout: "#666666",
  MultiHeadAttention: "#ff00ff", // 玫红
  Embedding: "#ff0088",
  PositionalEncoding: "#cc0066",
  LSTM: "#0088ff",
  GRU: "#00aaff",
  Split: "#ffffff",
  Merge: "#ffffff",
  ResidualAdd: "#ffaa00",
  // ...
};

export function getEmissiveIntensity(node: NetworkNode, isSelected: boolean): number {
  if (isSelected) return 0.8;
  if (node.outputShape === null) return 0.0;  // 错误层不发光
  return 0.3;
}
```

## 5. 布局算法

```typescript
// src/components/TensorCube3D/LayoutEngine.ts
export interface NodePosition3D {
  id: string;
  x: number;  // 主流方向（左→右）
  y: number;  // 分支高度
  z: number;  // 深度（多分支时使用）
}

export function layoutNodes(graph: NetworkGraph): NodePosition3D[] {
  // 1. 拓扑排序得到层级
  const layers = topologicalLayers(graph);

  const positions: NodePosition3D[] = [];
  const SPACING_X = 5;
  const SPACING_Y = 4;

  for (let layerIdx = 0; layerIdx < layers.length; layerIdx++) {
    const layer = layers[layerIdx];
    // 同层节点垂直排列
    for (let i = 0; i < layer.length; i++) {
      positions.push({
        id: layer[i].id,
        x: layerIdx * SPACING_X,
        y: (i - (layer.length - 1) / 2) * SPACING_Y,
        z: 0,
      });
    }
  }

  return positions;
}
```

**残差连接**：edges 在 3D 空间用弯曲的管道（TubeGeometry）连接，区别于直线主流。

## 6. 立方体组件

```tsx
// src/components/TensorCube3D/TensorBlock.tsx
import { useFrame } from "@react-three/fiber";
import { useRef, useState } from "react";
import * as THREE from "three";

interface Props {
  node: NetworkNode;
  position: [number, number, number];
  isSelected: boolean;
  onSelect: (id: string) => void;
}

export function TensorBlock({ node, position, isSelected, onSelect }: Props) {
  const meshRef = useRef<THREE.Mesh>(null!);
  const [hovered, setHovered] = useState(false);
  const size = shapeToBoxSize(node.outputShape ?? [1]);
  const color = LAYER_COLORS[node.type];

  useFrame((_, delta) => {
    if (isSelected) {
      meshRef.current.rotation.y += delta * 0.3;  // 选中时缓慢旋转
    }
  });

  return (
    <group position={position}>
      <mesh
        ref={meshRef}
        onClick={() => onSelect(node.id)}
        onPointerOver={() => setHovered(true)}
        onPointerOut={() => setHovered(false)}
      >
        <boxGeometry args={size} />
        <meshStandardMaterial
          color={color}
          emissive={color}
          emissiveIntensity={getEmissiveIntensity(node, isSelected)}
          transparent
          opacity={hovered ? 0.95 : 0.75}
        />
      </mesh>

      {/* 文字标签 */}
      <Text position={[0, size[1] / 2 + 0.5, 0]} fontSize={0.4}>
        {node.type}
      </Text>

      {/* Shape 数字 */}
      <Text position={[0, -size[1] / 2 - 0.5, 0]} fontSize={0.25}>
        {node.outputShape ? `[${node.outputShape.join("×")}]` : "?"}
      </Text>
    </group>
  );
}
```

## 7. 数据流粒子

```tsx
// src/components/TensorCube3D/DataFlowParticles.tsx
import { useFrame } from "@react-three/fiber";
import { Points, PointMaterial } from "@react-three/drei";
import { useRef, useMemo } from "react";

interface Props {
  edges: Array<{ from: [number, number, number]; to: [number, number, number] }>;
  particlesPerEdge: number;
}

export function DataFlowParticles({ edges, particlesPerEdge = 20 }: Props) {
  const positions = useMemo(() => {
    const arr = new Float32Array(edges.length * particlesPerEdge * 3);
    return arr;
  }, [edges, particlesPerEdge]);

  const progressRef = useRef<Float32Array>(
    new Float32Array(edges.length * particlesPerEdge).map(() => Math.random())
  );

  useFrame((_, delta) => {
    edges.forEach((edge, ei) => {
      for (let pi = 0; pi < particlesPerEdge; pi++) {
        const idx = ei * particlesPerEdge + pi;
        let progress = progressRef.current[idx] + delta * 0.5;
        if (progress > 1) progress -= 1;
        progressRef.current[idx] = progress;

        const x = edge.from[0] + (edge.to[0] - edge.from[0]) * progress;
        const y = edge.from[1] + (edge.to[1] - edge.from[1]) * progress;
        const z = edge.from[2] + (edge.to[2] - edge.from[2]) * progress;

        positions[idx * 3] = x;
        positions[idx * 3 + 1] = y;
        positions[idx * 3 + 2] = z;
      }
    });
    // 触发 update
  });

  return (
    <Points positions={positions}>
      <PointMaterial size={0.08} color="#00f5ff" transparent opacity={0.8} />
    </Points>
  );
}
```

## 8. LOD 优化（性能关键）

50 层 ResNet 没问题；但如果用户导入了 ViT-Huge（1000+ 层）会卡。

```typescript
// src/components/TensorCube3D/LODController.ts
export function getLODForNode(
  node: NetworkNode,
  cameraDistance: number,
  totalNodes: number
): "full" | "simplified" | "billboard" {
  if (totalNodes < 30) return "full";
  if (cameraDistance < 20) return "full";
  if (cameraDistance < 60) return "simplified";  // 不显示文字
  return "billboard";  // 仅显示一个色块
}
```

```tsx
// 在 TensorBlock 内
const lod = getLODForNode(node, cameraDistance, totalNodes);

return (
  <group position={position}>
    {lod === "full" && <FullBlock node={node} />}
    {lod === "simplified" && <SimplifiedBlock node={node} />}
    {lod === "billboard" && <BillboardSprite node={node} />}
  </group>
);
```

## 9. 性能预算

| 场景 | 帧率目标 |
|---|---|
| 10 层网络 | 60fps |
| 50 层网络 | 60fps |
| 100 层网络 | 30fps |
| 1000 层网络（ViT-Huge） | 15fps（带 LOD） |

测试设备：M2 MacBook Air（中端），Chrome 120。

## 10. UI 集成

新增 viewMode：

```typescript
// src/hooks/useNetworkDesigner.ts
type ViewMode = "list" | "visual" | "3d";  // v1 已有 list/visual，新增 3d

const [viewMode, setViewMode] = useState<ViewMode>("list");
```

App header 中添加第三个切换按钮：

```tsx
<button onClick={() => setViewMode("3d")}>
  <CubeIcon />
  3D 视图
</button>
```

## 11. 测试

```typescript
// src/components/TensorCube3D/tensorCube.test.tsx
describe("TensorCube3D", () => {
  it("renders all nodes from a graph", () => {
    const graph = buildResNet18Graph();
    const { container } = render(<TensorCube3D graph={graph} />);
    // 由于 Three.js 不容易测试 DOM，主要测 LayoutEngine
  });

  it("layout positions are deterministic", () => {
    const positions = layoutNodes(graph);
    expect(positions).toMatchSnapshot();
  });

  it("shapeToBoxSize handles all shape ranks", () => { ... });

  it("LODController returns correct level", () => { ... });
});
```

## 12. 文件清单

- `src/components/TensorCube3D/index.tsx`
- `src/components/TensorCube3D/Scene.tsx`
- `src/components/TensorCube3D/TensorBlock.tsx`
- `src/components/TensorCube3D/DataFlowParticles.tsx`
- `src/components/TensorCube3D/LayoutEngine.ts`
- `src/components/TensorCube3D/ColorScheme.ts`
- `src/components/TensorCube3D/LODController.ts`
- `src/components/TensorCube3D/HoverInfo.tsx`
- `src/components/TensorCube3D/tensorCube.test.tsx`
- `package.json` 添加 three / r3f 相关依赖
