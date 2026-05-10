import { describe, expect, it } from "vitest";
import { ParseError, pytorchParser } from "./index";

const SIMPLE_MODEL = `
import torch
import torch.nn as nn
import torch.nn.functional as F

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1)
        self.bn = nn.BatchNorm2d(16)
        self.drop = nn.Dropout(p=0.25)

    def forward(self, x):
        out = self.conv(x)
        out = self.bn(out)
        out = F.relu(out)
        out = self.drop(out)
        return out
`;

describe("pytorchParser", () => {
  it("detects PyTorch source", () => {
    expect(pytorchParser.canParse(SIMPLE_MODEL)).toBe(true);
  });

  it("parses common v1 layers from __init__ and forward", async () => {
    const result = await pytorchParser.parse(SIMPLE_MODEL);

    expect(result.metadata.moduleName).toBe("Tiny");
    expect(result.graph.nodes.map((node) => node.type)).toEqual([
      "Split",
      "Conv2d",
      "BatchNorm2d",
      "ReLU",
      "Dropout",
    ]);
    expect(result.graph.nodes[1].params).toMatchObject({
      in_channels: 3,
      out_channels: 16,
      kernel_size: 3,
      stride: 2,
      padding: 1,
    });
    expect(result.unsupported).toHaveLength(0);
  });

  it("falls back to declaration order when forward is missing", async () => {
    const result = await pytorchParser.parse(`
import torch.nn as nn

class DeclaredOnly(nn.Module):
    def __init__(self):
        self.fc = nn.Linear(128, 10)
`);

    expect(result.graph.nodes).toHaveLength(1);
    expect(result.graph.nodes[0].type).toBe("Linear");
    expect(result.warnings[0].message).toContain("No forward method");
  });

  it("represents += residuals with Split and ResidualAdd nodes", async () => {
    const result = await pytorchParser.parse(`
import torch.nn as nn

class Residual(nn.Module):
    def __init__(self):
        self.conv = nn.Conv2d(3, 3, 3, padding=1)

    def forward(self, x):
        identity = x
        out = self.conv(x)
        out += identity
        return out
`);

    expect(result.graph.nodes.map((node) => node.type)).toContain("Split");
    expect(result.graph.nodes.map((node) => node.type)).toContain("ResidualAdd");
    expect(result.graph.edges.some((edge) => edge.targetId.includes("residualadd"))).toBe(true);
  });

  it("maps roadmap v2 module layers instead of reporting them unsupported", async () => {
    const result = await pytorchParser.parse(`
import torch.nn as nn

class V2Only(nn.Module):
    def __init__(self):
        self.deconv = nn.ConvTranspose2d(3, 8, kernel_size=2, stride=2)
        self.group = nn.GroupNorm(4, 8)
        self.norm = nn.LayerNorm([448, 448])
        self.gelu = nn.GELU()
        self.silu = nn.SiLU()
        self.avg = nn.AvgPool2d(2, 2)
        self.conv1 = nn.Conv1d(4, 12, kernel_size=3, padding=1)
        self.embed = nn.Embedding(1000, 64)
        self.lstm = nn.LSTM(64, 32, batch_first=True)
        self.gru = nn.GRU(32, 16, batch_first=True)
        self.rnn = nn.RNN(16, 8, batch_first=True)
`);

    expect(result.unsupported).toHaveLength(0);
    expect(result.graph.nodes.map((node) => node.type)).toEqual([
      "ConvTranspose2d",
      "GroupNorm",
      "LayerNorm",
      "GELU",
      "SiLU",
      "AvgPool2d",
      "Conv1d",
      "Embedding",
      "LSTM",
      "GRU",
      "RNN",
    ]);
  });

  it("throws a ParseError for unbalanced delimiters", async () => {
    await expect(pytorchParser.parse("import torch\nx = torch.randn(1, 3")).rejects.toBeInstanceOf(ParseError);
  });
});
