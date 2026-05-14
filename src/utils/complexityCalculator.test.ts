import { describe, it, expect } from "vitest";
import {
  countParams,
  countFLOPs,
  estimateMemory,
  summarizeComplexity,
  formatBigNumber,
  formatBytes,
} from "./complexityCalculator";
import type { NetworkNode, Shape } from "../types";

function makeNode(
  type: NetworkNode["type"],
  params: NetworkNode["params"],
  outputShape: Shape | null = null
): NetworkNode {
  return {
    id: `test-${type}`,
    type,
    params,
    inputShape: null,
    outputShape,
    position: { x: 0, y: 0 },
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
  } as any;
}

describe("countParams", () => {
  it("calculates Conv2d params correctly", () => {
    const n = makeNode("Conv2d", {
      in_channels: 3,
      out_channels: 64,
      kernel_size: 3,
      stride: 1,
      padding: 1,
    });
    // 64 * 3 * 3 * 3 + 64 = 1728 + 64 = 1792
    expect(countParams(n)).toBe(1792);
  });

  it("calculates Linear params correctly", () => {
    const n = makeNode("Linear", { in_features: 512, out_features: 256 });
    // 512 * 256 + 256 = 131072 + 256 = 131328
    expect(countParams(n)).toBe(131328);
  });

  it("calculates BatchNorm2d params correctly", () => {
    const n = makeNode("BatchNorm2d", { num_features: 64 });
    // 2 * 64 = 128
    expect(countParams(n)).toBe(128);
  });

  it("calculates MultiHeadAttention params correctly", () => {
    const n = makeNode("MultiHeadAttention", {
      embed_dim: 512,
      num_heads: 8,
      dropout: 0.1,
    });
    // 4 * 512 * 512 + 4 * 512 = 1048576 + 2048 = 1050624
    expect(countParams(n)).toBe(1050624);
  });

  it("calculates v2 learnable params conservatively", () => {
    expect(
      countParams(
        makeNode("ConvTranspose2d" as never, {
          in_channels: 16,
          out_channels: 8,
          kernel_size: 4,
          stride: 2,
          padding: 1,
          output_padding: 0,
        } as never)
      )
    ).toBe(2056);

    expect(countParams(makeNode("GroupNorm" as never, { num_groups: 8, num_channels: 32 } as never))).toBe(64);
    expect(countParams(makeNode("LayerNorm" as never, { normalized_shape: [64], eps: 0.00001 } as never))).toBe(128);
    expect(countParams(makeNode("Embedding" as never, { vocab_size: 1000, embed_dim: 64 } as never))).toBe(64000);

    expect(
      countParams(
        makeNode("LSTM" as never, {
          input_size: 16,
          hidden_size: 32,
          num_layers: 1,
          bidirectional: false,
          batch_first: true,
        } as never)
      )
    ).toBe(6400);
  });

  it("calculates depthwise and separable convolution params", () => {
    expect(
      countParams(
        makeNode("DepthwiseConv2d" as never, {
          in_channels: 8,
          kernel_size: 3,
          stride: 1,
          padding: 1,
          depth_multiplier: 2,
        } as never)
      )
    ).toBe(160);

    expect(
      countParams(
        makeNode("SeparableConv2d" as never, {
          in_channels: 8,
          out_channels: 24,
          kernel_size: 3,
          stride: 1,
          padding: 1,
          depth_multiplier: 1,
        } as never)
      )
    ).toBe(288);
  });

  it("returns 0 for ReLU", () => {
    const n = makeNode("ReLU", {});
    expect(countParams(n)).toBe(0);
  });

  it("returns 0 for MaxPool2d", () => {
    const n = makeNode("MaxPool2d", {
      kernel_size: 2,
      stride: 2,
      padding: 0,
    });
    expect(countParams(n)).toBe(0);
  });

  it("returns 0 for Dropout, Flatten, Reshape, Split, Merge", () => {
    const nodes: NetworkNode[] = [
      makeNode("Dropout", { p: 0.5 }),
      makeNode("Flatten", { start_dim: 1, end_dim: -1 }),
      makeNode("Reshape", { target_shape: [-1, 512] }),
      makeNode("Split", { num_branches: 2 }),
      makeNode("Merge", { mode: "add", dim: 1 }),
    ] as unknown as NetworkNode[];
    for (const n of nodes) {
      expect(countParams(n)).toBe(0);
    }
  });
});

describe("countFLOPs", () => {
  it("returns 0 when outputShape is null", () => {
    const n = makeNode("Conv2d", {
      in_channels: 3,
      out_channels: 64,
      kernel_size: 3,
      stride: 1,
      padding: 1,
    }, null);
    expect(countFLOPs(n)).toBe(0);
  });

  it("calculates Conv2d FLOPs correctly", () => {
    // outputShape: [1, 64, 224, 224]
    const n = makeNode("Conv2d", {
      in_channels: 3,
      out_channels: 64,
      kernel_size: 3,
      stride: 1,
      padding: 1,
    }, [1, 64, 224, 224]);
    // 2 * 64 * 3 * 9 * 224 * 224 = 2 * 64 * 3 * 9 * 50176 = 2 * 64 * 3 * 451584
    // = 2 * 64 * 1354752 = 2 * 86704128 = 173408256
    expect(countFLOPs(n)).toBe(173408256);
  });

  it("calculates Linear FLOPs correctly", () => {
    const n = makeNode("Linear", { in_features: 512, out_features: 256 }, [1, 256]);
    // 2 * 512 * 256 = 262144
    expect(countFLOPs(n)).toBe(262144);
  });

  it("calculates BatchNorm2d FLOPs correctly", () => {
    const n = makeNode("BatchNorm2d", { num_features: 64 }, [1, 64, 112, 112]);
    // total elements = 1 * 64 * 112 * 112 = 802816
    // 4 * 802816 = 3211264
    expect(countFLOPs(n)).toBe(3211264);
  });

  it("calculates MaxPool2d FLOPs correctly", () => {
    const n = makeNode("MaxPool2d", { kernel_size: 2, stride: 2, padding: 0 }, [1, 64, 112, 112]);
    // 64 * 112 * 112 * 4 = 3211264
    expect(countFLOPs(n)).toBe(3211264);
  });

  it("calculates ReLU FLOPs as element count", () => {
    const n = makeNode("ReLU", {}, [1, 64, 112, 112]);
    // 1 * 64 * 112 * 112 = 802816
    expect(countFLOPs(n)).toBe(802816);
  });

  it("calculates FLOPs for v2 convolution and recurrent layers", () => {
    expect(
      countFLOPs(
        makeNode(
          "Conv1d" as never,
          { in_channels: 4, out_channels: 12, kernel_size: 3, stride: 2, padding: 1 } as never,
          [1, 12, 16]
        )
      )
    ).toBe(4608);

    expect(
      countFLOPs(
        makeNode(
          "GRU" as never,
          {
            input_size: 16,
            hidden_size: 32,
            num_layers: 1,
            bidirectional: false,
            batch_first: true,
          } as never,
          [2, 10, 32]
        )
      )
    ).toBe(184320);
  });

  it("counts elementwise v2 activation FLOPs", () => {
    for (const layerType of ["GELU", "SiLU", "Sigmoid", "Tanh"] as const) {
      const n = makeNode(layerType as never, {} as never, [1, 4, 8, 8]);
      expect(countFLOPs(n)).toBeGreaterThan(0);
    }
  });

  it("returns 0 for Dropout FLOPs", () => {
    const n = makeNode("Dropout", { p: 0.5 }, [1, 64, 112, 112]);
    expect(countFLOPs(n)).toBe(0);
  });

  it("returns 0 for outputShape being empty array", () => {
    const n = makeNode("Conv2d", {
      in_channels: 3,
      out_channels: 64,
      kernel_size: 3,
      stride: 1,
      padding: 1,
    }, []);
    expect(countFLOPs(n)).toBe(0);
  });
});

describe("estimateMemory", () => {
  it("returns only params bytes when outputShape is null", () => {
    const n = makeNode("Conv2d", {
      in_channels: 3,
      out_channels: 64,
      kernel_size: 3,
      stride: 1,
      padding: 1,
    }, null);
    // params = 1792, bytes = 1792 * 4 = 7168
    expect(estimateMemory(n)).toBe(7168);
  });

  it("includes activation memory when outputShape is available", () => {
    const n = makeNode("Conv2d", {
      in_channels: 3,
      out_channels: 64,
      kernel_size: 3,
      stride: 1,
      padding: 1,
    }, [1, 64, 224, 224]);
    // params = 1792, params_bytes = 7168
    // activation = 1 * 64 * 224 * 224 = 3211264 elements * 4 = 12845056
    // total = 7168 + 12845056 = 12852224
    expect(estimateMemory(n)).toBe(12852224);
  });
});

describe("summarizeComplexity", () => {
  it("returns zeros for empty nodes array", () => {
    const result = summarizeComplexity([]);
    expect(result.totalParams).toBe(0);
    expect(result.totalFLOPs).toBe(0);
    expect(result.totalMemory).toBe(0);
    expect(result.layerDetails).toHaveLength(0);
  });

  it("aggregates multiple nodes correctly", () => {
    const nodes: NetworkNode[] = [
      makeNode("Conv2d", {
        in_channels: 3,
        out_channels: 64,
        kernel_size: 3,
        stride: 1,
        padding: 1,
      }, [1, 64, 224, 224]),
      makeNode("ReLU", {}, [1, 64, 224, 224]),
      makeNode("Linear", { in_features: 64, out_features: 10 }, [1, 10]),
    ] as NetworkNode[];

    const result = summarizeComplexity(nodes);
    expect(result.totalParams).toBeGreaterThan(0);
    expect(result.totalFLOPs).toBeGreaterThan(0);
    expect(result.totalMemory).toBeGreaterThan(0);
    expect(result.layerDetails).toHaveLength(3);
    expect(result.layerDetails[0].type).toBe("Conv2d");
    expect(result.layerDetails[1].type).toBe("ReLU");
    expect(result.layerDetails[2].type).toBe("Linear");
    // ReLU has 0 params
    expect(result.layerDetails[1].params).toBe(0);
    // but non-zero FLOPs
    expect(result.layerDetails[1].flops).toBeGreaterThan(0);
  });
});

describe("formatBigNumber", () => {
  it("formats small numbers as integers", () => {
    expect(formatBigNumber(0)).toBe("0");
    expect(formatBigNumber(999)).toBe("999");
  });

  it("formats thousands as K", () => {
    expect(formatBigNumber(1000)).toBe("1.00K");
    expect(formatBigNumber(1500)).toBe("1.50K");
    expect(formatBigNumber(999999)).toBe("1000.00K");
  });

  it("formats millions as M", () => {
    expect(formatBigNumber(1000000)).toBe("1.00M");
    expect(formatBigNumber(2500000)).toBe("2.50M");
  });

  it("formats billions as G", () => {
    expect(formatBigNumber(1000000000)).toBe("1.00G");
  });
});

describe("formatBytes", () => {
  it("formats bytes", () => {
    expect(formatBytes(512)).toBe("512 B");
  });

  it("formats KB", () => {
    expect(formatBytes(2048)).toBe("2.00 KB");
  });

  it("formats MB", () => {
    expect(formatBytes(2097152)).toBe("2.00 MB");
  });

  it("formats GB", () => {
    expect(formatBytes(2147483648)).toBe("2.00 GB");
  });
});
