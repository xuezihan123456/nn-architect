import { describe, it, expect } from "vitest";
import { calculateOutputShape, validateLayerParams, recalcGraphShapes } from "./shapeCalculator";

// ===========================================================================
// Conv2d
// ===========================================================================
describe("Conv2d", () => {
  it("标准 3x3 卷积 padding=1 stride=1，空间尺寸不变", () => {
    // [1, 3, 224, 224] -> Conv2d(3, 64, k=3, s=1, p=1) -> [1, 64, 224, 224]
    const out = calculateOutputShape([1, 3, 224, 224], "Conv2d", {
      in_channels: 3,
      out_channels: 64,
      kernel_size: 3,
      stride: 1,
      padding: 1,
    });
    expect(out).toEqual([1, 64, 224, 224]);
  });

  it("stride=2 下采样", () => {
    // floor((224 + 2*1 - 3)/2) + 1 = floor(223/2) + 1 = 111 + 1 = 112
    const out = calculateOutputShape([1, 64, 224, 224], "Conv2d", {
      in_channels: 64,
      out_channels: 128,
      kernel_size: 3,
      stride: 2,
      padding: 1,
    });
    expect(out).toEqual([1, 128, 112, 112]);
  });

  it("输入通道数不匹配时抛错", () => {
    expect(() =>
      calculateOutputShape([1, 3, 32, 32], "Conv2d", {
        in_channels: 64,
        out_channels: 128,
        kernel_size: 3,
        stride: 1,
        padding: 1,
      })
    ).toThrow("不匹配");
  });

  it("输入维度不是 4 维时抛错", () => {
    expect(() =>
      calculateOutputShape([1, 512], "Conv2d", {
        in_channels: 512,
        out_channels: 256,
        kernel_size: 3,
        stride: 1,
        padding: 1,
      })
    ).toThrow("4 维");
  });

  it("输出空间维度为非正数时抛错", () => {
    // kernel=5, stride=1, padding=0, H=3 -> (3+0-5)/1+1 = -1
    expect(() =>
      calculateOutputShape([1, 3, 3, 3], "Conv2d", {
        in_channels: 3,
        out_channels: 64,
        kernel_size: 5,
        stride: 1,
        padding: 0,
      })
    ).toThrow("非正数");
  });
});

// ===========================================================================
// Linear
// ===========================================================================
describe("Linear", () => {
  it("标准全连接层", () => {
    // [1, 512] -> Linear(512, 256) -> [1, 256]
    const out = calculateOutputShape([1, 512], "Linear", {
      in_features: 512,
      out_features: 256,
    });
    expect(out).toEqual([1, 256]);
  });

  it("支持高维输入（对最后一维做变换）", () => {
    // [2, 10, 512] -> Linear(512, 64) -> [2, 10, 64]
    const out = calculateOutputShape([2, 10, 512], "Linear", {
      in_features: 512,
      out_features: 64,
    });
    expect(out).toEqual([2, 10, 64]);
  });

  it("in_features 不匹配时抛错", () => {
    expect(() =>
      calculateOutputShape([1, 256], "Linear", {
        in_features: 512,
        out_features: 128,
      })
    ).toThrow("不匹配");
  });
});

// ===========================================================================
// MaxPool2d
// ===========================================================================
describe("MaxPool2d", () => {
  it("标准 2x2 池化 stride=2", () => {
    // floor((224+0-2)/2)+1 = 112
    const out = calculateOutputShape([1, 64, 224, 224], "MaxPool2d", {
      kernel_size: 2,
      stride: 2,
      padding: 0,
    });
    expect(out).toEqual([1, 64, 112, 112]);
  });

  it("3x3 池化 stride=2 padding=1", () => {
    // floor((224+2-3)/2)+1 = floor(223/2)+1 = 112
    const out = calculateOutputShape([1, 64, 224, 224], "MaxPool2d", {
      kernel_size: 3,
      stride: 2,
      padding: 1,
    });
    expect(out).toEqual([1, 64, 112, 112]);
  });
});

// ===========================================================================
// BatchNorm2d
// ===========================================================================
describe("BatchNorm2d", () => {
  it("shape 保持不变", () => {
    const out = calculateOutputShape([1, 64, 112, 112], "BatchNorm2d", {
      num_features: 64,
    });
    expect(out).toEqual([1, 64, 112, 112]);
  });

  it("通道数不匹配时抛错", () => {
    expect(() =>
      calculateOutputShape([1, 64, 112, 112], "BatchNorm2d", {
        num_features: 128,
      })
    ).toThrow("不匹配");
  });
});

// ===========================================================================
// Flatten
// ===========================================================================
describe("Flatten", () => {
  it("默认 start_dim=1, end_dim=-1", () => {
    // [1, 64, 7, 7] -> Flatten(1, -1) -> [1, 64*7*7] = [1, 3136]
    const out = calculateOutputShape([1, 64, 7, 7], "Flatten", {
      start_dim: 1,
      end_dim: -1,
    });
    expect(out).toEqual([1, 3136]);
  });

  it("部分展平 start_dim=2, end_dim=3", () => {
    // [2, 64, 7, 7] -> Flatten(2, 3) -> [2, 64, 49]
    const out = calculateOutputShape([2, 64, 7, 7], "Flatten", {
      start_dim: 2,
      end_dim: 3,
    });
    expect(out).toEqual([2, 64, 49]);
  });

  it("完全展平 start_dim=0, end_dim=-1", () => {
    // [2, 3, 4] -> Flatten(0, -1) -> [24]
    const out = calculateOutputShape([2, 3, 4], "Flatten", {
      start_dim: 0,
      end_dim: -1,
    });
    expect(out).toEqual([24]);
  });
});

// ===========================================================================
// Reshape
// ===========================================================================
describe("Reshape", () => {
  it("带 -1 自动推断", () => {
    // [2, 3, 4] total=24 -> [-1, 6] -> [4, 6]
    const out = calculateOutputShape([2, 3, 4], "Reshape", {
      target_shape: [-1, 6],
    });
    expect(out).toEqual([4, 6]);
  });

  it("显式 target_shape", () => {
    // [1, 3136] -> [1, 64, 7, 7] total=3136
    const out = calculateOutputShape([1, 3136], "Reshape", {
      target_shape: [1, 64, 7, 7],
    });
    expect(out).toEqual([1, 64, 7, 7]);
  });

  it("元素数不匹配时抛错", () => {
    expect(() =>
      calculateOutputShape([2, 3, 4], "Reshape", {
        target_shape: [5, 5],
      })
    ).toThrow("不匹配");
  });

  it("多个 -1 时抛错", () => {
    expect(() =>
      validateLayerParams("Reshape", { target_shape: [-1, -1, 3] })
    ).toThrow("最多只能有一个 -1");
  });
});

// ===========================================================================
// MultiHeadAttention
// ===========================================================================
describe("MultiHeadAttention", () => {
  it("标准 MHA shape 保持 embed_dim", () => {
    // [2, 10, 512] -> MHA(512, 8) -> [2, 10, 512]
    const out = calculateOutputShape([2, 10, 512], "MultiHeadAttention", {
      embed_dim: 512,
      num_heads: 8,
      dropout: 0.0,
    });
    expect(out).toEqual([2, 10, 512]);
  });

  it("embed_dim 不匹配时抛错", () => {
    expect(() =>
      calculateOutputShape([2, 10, 256], "MultiHeadAttention", {
        embed_dim: 512,
        num_heads: 8,
        dropout: 0.0,
      })
    ).toThrow("不匹配");
  });

  it("embed_dim 不能被 num_heads 整除时抛错", () => {
    expect(() =>
      validateLayerParams("MultiHeadAttention", {
        embed_dim: 512,
        num_heads: 7,
        dropout: 0.0,
      })
    ).toThrow("整除");
  });
});

// ===========================================================================
// ReLU
// ===========================================================================
describe("ReLU", () => {
  it("shape 保持不变", () => {
    const out = calculateOutputShape([1, 64, 112, 112], "ReLU", {});
    expect(out).toEqual([1, 64, 112, 112]);
  });

  it("任意维度 shape 保持不变", () => {
    const out = calculateOutputShape([8, 256], "ReLU", {});
    expect(out).toEqual([8, 256]);
  });
});

// ===========================================================================
// Dropout
// ===========================================================================
describe("Dropout", () => {
  it("shape 保持不变", () => {
    const out = calculateOutputShape([2, 10, 512], "Dropout", { p: 0.5 });
    expect(out).toEqual([2, 10, 512]);
  });

  it("p 超出范围时抛错", () => {
    expect(() =>
      validateLayerParams("Dropout", { p: 1.5 })
    ).toThrow("[0, 1]");
  });
});

// ===========================================================================
// validateLayerParams 边界情况
// ===========================================================================
describe("validateLayerParams", () => {
  it("kernel_size <= 0 时抛错", () => {
    expect(() =>
      validateLayerParams("Conv2d", {
        in_channels: 3,
        out_channels: 64,
        kernel_size: 0,
        stride: 1,
        padding: 0,
      })
    ).toThrow("正整数");
  });

  it("stride <= 0 时抛错", () => {
    expect(() =>
      validateLayerParams("MaxPool2d", {
        kernel_size: 2,
        stride: 0,
        padding: 0,
      })
    ).toThrow("正整数");
  });

  it("padding < 0 时抛错", () => {
    expect(() =>
      validateLayerParams("Conv2d", {
        in_channels: 3,
        out_channels: 64,
        kernel_size: 3,
        stride: 1,
        padding: -1,
      })
    ).toThrow("非负整数");
  });
});

// ===========================================================================
// 端到端管道测试：模拟典型 CNN 流程
// ===========================================================================
// ===========================================================================
// AdaptiveAvgPool2d
// ===========================================================================
describe("AdaptiveAvgPool2d", () => {
  it("输出 [1, 1]", () => {
    const out = calculateOutputShape([1, 512, 7, 7], "AdaptiveAvgPool2d", {
      output_size: [1, 1],
    });
    expect(out).toEqual([1, 512, 1, 1]);
  });

  it("输出 [7, 7]", () => {
    const out = calculateOutputShape([1, 256, 14, 14], "AdaptiveAvgPool2d", {
      output_size: [7, 7],
    });
    expect(out).toEqual([1, 256, 7, 7]);
  });

  it("非 4 维输入时抛错", () => {
    expect(() =>
      calculateOutputShape([1, 512], "AdaptiveAvgPool2d", {
        output_size: [1, 1],
      })
    ).toThrow("4 维");
  });
});

// ===========================================================================
// Split
// ===========================================================================
describe("Split", () => {
  it("pass-through shape", () => {
    const out = calculateOutputShape([1, 64, 32, 32], "Split", {
      num_branches: 2,
    });
    expect(out).toEqual([1, 64, 32, 32]);
  });

  it("num_branches < 2 时抛错", () => {
    expect(() =>
      validateLayerParams("Split", { num_branches: 1 })
    ).toThrow(">= 2");
  });
});

// ===========================================================================
// Merge
// ===========================================================================
describe("Merge", () => {
  it("add 模式 pass-through (单输入线性模式)", () => {
    const out = calculateOutputShape([1, 64, 32, 32], "Merge", {
      mode: "add",
      dim: 1,
    });
    expect(out).toEqual([1, 64, 32, 32]);
  });

  it("concat 模式 pass-through (单输入线性模式)", () => {
    const out = calculateOutputShape([1, 64, 32, 32], "Merge", {
      mode: "concat",
      dim: 1,
    });
    expect(out).toEqual([1, 64, 32, 32]);
  });

  it("无效 mode 时抛错", () => {
    expect(() =>
      validateLayerParams("Merge", { mode: "mul" as "add", dim: 1 })
    ).toThrow("'add' 或 'concat'");
  });
});

// ===========================================================================
// DAG 拓扑传播 (recalcGraphShapes)
// ===========================================================================
describe("recalcGraphShapes", () => {
  it("线性模式（edges=[]）和旧行为一致", () => {
    const result = recalcGraphShapes({
      nodes: [
        { id: "a", type: "Conv2d", params: { in_channels: 3, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 }, inputShape: null, outputShape: null, position: { x: 0, y: 0 } },
        { id: "b", type: "ReLU", params: {}, inputShape: null, outputShape: null, position: { x: 0, y: 0 } },
      ],
      edges: [],
      inputShape: [1, 3, 224, 224],
    });
    expect(result[0].inputShape).toEqual([1, 3, 224, 224]);
    expect(result[0].outputShape).toEqual([1, 64, 224, 224]);
    expect(result[1].inputShape).toEqual([1, 64, 224, 224]);
    expect(result[1].outputShape).toEqual([1, 64, 224, 224]);
  });

  it("DAG: Split → 双分支 → Merge(add)", () => {
    const result = recalcGraphShapes({
      nodes: [
        { id: "split", type: "Split", params: { num_branches: 2 }, inputShape: null, outputShape: null, position: { x: 0, y: 0 } },
        { id: "conv_a", type: "Conv2d", params: { in_channels: 64, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 }, inputShape: null, outputShape: null, position: { x: 0, y: 0 } },
        { id: "conv_b", type: "Conv2d", params: { in_channels: 64, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 }, inputShape: null, outputShape: null, position: { x: 0, y: 0 } },
        { id: "merge", type: "Merge", params: { mode: "add", dim: 1 }, inputShape: null, outputShape: null, position: { x: 0, y: 0 } },
      ],
      edges: [
        { id: "e1", sourceId: "split", targetId: "conv_a" },
        { id: "e2", sourceId: "split", targetId: "conv_b" },
        { id: "e3", sourceId: "conv_a", targetId: "merge" },
        { id: "e4", sourceId: "conv_b", targetId: "merge" },
      ],
      inputShape: [1, 64, 32, 32],
    });

    // Split: pass-through
    expect(result[0].outputShape).toEqual([1, 64, 32, 32]);
    // 两条 Conv 分支
    expect(result[1].outputShape).toEqual([1, 64, 32, 32]);
    expect(result[2].outputShape).toEqual([1, 64, 32, 32]);
    // Merge(add): shape 不变
    expect(result[3].inputShape).toEqual([1, 64, 32, 32]);
    expect(result[3].outputShape).toEqual([1, 64, 32, 32]);
  });

  it("DAG: Split → 双分支 → Merge(concat) 通道翻倍", () => {
    const result = recalcGraphShapes({
      nodes: [
        { id: "split", type: "Split", params: { num_branches: 2 }, inputShape: null, outputShape: null, position: { x: 0, y: 0 } },
        { id: "conv_a", type: "Conv2d", params: { in_channels: 64, out_channels: 32, kernel_size: 3, stride: 1, padding: 1 }, inputShape: null, outputShape: null, position: { x: 0, y: 0 } },
        { id: "conv_b", type: "Conv2d", params: { in_channels: 64, out_channels: 32, kernel_size: 3, stride: 1, padding: 1 }, inputShape: null, outputShape: null, position: { x: 0, y: 0 } },
        { id: "merge", type: "Merge", params: { mode: "concat", dim: 1 }, inputShape: null, outputShape: null, position: { x: 0, y: 0 } },
      ],
      edges: [
        { id: "e1", sourceId: "split", targetId: "conv_a" },
        { id: "e2", sourceId: "split", targetId: "conv_b" },
        { id: "e3", sourceId: "conv_a", targetId: "merge" },
        { id: "e4", sourceId: "conv_b", targetId: "merge" },
      ],
      inputShape: [1, 64, 32, 32],
    });

    // Merge(concat, dim=1): 32 + 32 = 64
    expect(result[3].inputShape).toEqual([1, 64, 32, 32]); // concat 结果
    expect(result[3].outputShape).toEqual([1, 64, 32, 32]);
  });

  it("某层计算失败时标记 null 并继续", () => {
    const result = recalcGraphShapes({
      nodes: [
        { id: "a", type: "Conv2d", params: { in_channels: 999, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 }, inputShape: null, outputShape: null, position: { x: 0, y: 0 } },
        { id: "b", type: "ReLU", params: {}, inputShape: null, outputShape: null, position: { x: 0, y: 0 } },
      ],
      edges: [],
      inputShape: [1, 3, 224, 224],
    });
    expect(result[0].outputShape).toBeNull(); // Conv 失败
    expect(result[1].inputShape).toBeNull();
    expect(result[1].outputShape).toBeNull();
  });
});

// ===========================================================================
// 端到端管道：含 AdaptiveAvgPool2d
// ===========================================================================
describe("端到端管道（含 AdaptiveAvgPool2d）", () => {
  it("Conv → BN → ReLU → AdaptiveAvgPool → Flatten → Linear", () => {
    let shape = [1, 3, 32, 32];

    shape = calculateOutputShape(shape, "Conv2d", {
      in_channels: 3, out_channels: 64, kernel_size: 3, stride: 1, padding: 1,
    });
    expect(shape).toEqual([1, 64, 32, 32]);

    shape = calculateOutputShape(shape, "BatchNorm2d", { num_features: 64 });
    shape = calculateOutputShape(shape, "ReLU", {});

    shape = calculateOutputShape(shape, "AdaptiveAvgPool2d", { output_size: [1, 1] });
    expect(shape).toEqual([1, 64, 1, 1]);

    shape = calculateOutputShape(shape, "Flatten", { start_dim: 1, end_dim: -1 });
    expect(shape).toEqual([1, 64]);

    shape = calculateOutputShape(shape, "Linear", { in_features: 64, out_features: 10 });
    expect(shape).toEqual([1, 10]);
  });
});

describe("端到端管道", () => {
  it("Conv -> BN -> ReLU -> Pool -> Flatten -> Linear", () => {
    let shape = [1, 3, 32, 32]; // CIFAR-10 输入

    // Conv2d(3, 32, k=3, s=1, p=1) -> [1, 32, 32, 32]
    shape = calculateOutputShape(shape, "Conv2d", {
      in_channels: 3, out_channels: 32, kernel_size: 3, stride: 1, padding: 1,
    });
    expect(shape).toEqual([1, 32, 32, 32]);

    // BatchNorm2d(32) -> [1, 32, 32, 32]
    shape = calculateOutputShape(shape, "BatchNorm2d", { num_features: 32 });
    expect(shape).toEqual([1, 32, 32, 32]);

    // ReLU -> [1, 32, 32, 32]
    shape = calculateOutputShape(shape, "ReLU", {});
    expect(shape).toEqual([1, 32, 32, 32]);

    // MaxPool2d(k=2, s=2) -> [1, 32, 16, 16]
    shape = calculateOutputShape(shape, "MaxPool2d", {
      kernel_size: 2, stride: 2, padding: 0,
    });
    expect(shape).toEqual([1, 32, 16, 16]);

    // Flatten(1, -1) -> [1, 32*16*16] = [1, 8192]
    shape = calculateOutputShape(shape, "Flatten", {
      start_dim: 1, end_dim: -1,
    });
    expect(shape).toEqual([1, 8192]);

    // Linear(8192, 10) -> [1, 10]
    shape = calculateOutputShape(shape, "Linear", {
      in_features: 8192, out_features: 10,
    });
    expect(shape).toEqual([1, 10]);
  });
});
