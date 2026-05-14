import { describe, expect, it } from "vitest";
import { NNAError, wrap } from "./NNAError";

describe("NNAError", () => {
  it("通过构造函数构建错误并保留所有上下文字段", () => {
    const err = new NNAError("SHAPE_MISMATCH", "形状不匹配", {
      nodeId: "node-7",
      suggestion: "将 in_channels 改为 64",
      docsUrl: "https://example.com/docs/shape",
    });

    expect(err).toBeInstanceOf(Error);
    expect(err).toBeInstanceOf(NNAError);
    expect(err.name).toBe("NNAError");
    expect(err.code).toBe("SHAPE_MISMATCH");
    expect(err.message).toBe("形状不匹配");
    expect(err.nodeId).toBe("node-7");
    expect(err.suggestion).toBe("将 in_channels 改为 64");
    expect(err.docsUrl).toBe("https://example.com/docs/shape");
  });

  it("toJSON 输出可序列化的结构并包含 stack 与底层 cause", () => {
    const cause = new Error("underlying");
    const err = new NNAError("EXPORT_FAILED", "导出失败", {
      nodeId: "n1",
      suggestion: "重试",
      cause,
    });

    const json = err.toJSON();
    expect(json.name).toBe("NNAError");
    expect(json.code).toBe("EXPORT_FAILED");
    expect(json.message).toBe("导出失败");
    expect(json.nodeId).toBe("n1");
    expect(json.suggestion).toBe("重试");
    expect(typeof json.stack === "string" || json.stack === undefined).toBe(true);
    expect(json.cause).toMatchObject({ name: "Error", message: "underlying" });

    // 必须可被 JSON.stringify
    const round = JSON.parse(JSON.stringify(json));
    expect(round.code).toBe("EXPORT_FAILED");
  });

  it("wrap 包装普通 Error 时保留 stack 与 message", () => {
    const original = new Error("boom");
    const wrapped = wrap(original, "PARSE_FAILED", {
      nodeId: "n2",
      suggestion: "检查输入",
    });

    expect(wrapped).toBeInstanceOf(NNAError);
    expect(wrapped.code).toBe("PARSE_FAILED");
    expect(wrapped.message).toBe("boom");
    expect(wrapped.nodeId).toBe("n2");
    expect(wrapped.suggestion).toBe("检查输入");
    expect(wrapped.cause).toBe(original);
    expect(wrapped.stack).toBe(original.stack);
  });

  it("wrap 包装字符串错误", () => {
    const wrapped = wrap("simple failure", "LLM_PROVIDER", {
      docsUrl: "https://example.com/llm",
    });

    expect(wrapped).toBeInstanceOf(NNAError);
    expect(wrapped.code).toBe("LLM_PROVIDER");
    expect(wrapped.message).toBe("simple failure");
    expect(wrapped.docsUrl).toBe("https://example.com/llm");
    expect(wrapped.cause).toBe("simple failure");
  });

  it("wrap 已是 NNAError 时保留原 code 并合并缺失的上下文", () => {
    const inner = new NNAError("HF_HUB", "hub 错误", { nodeId: "hub-1" });
    const wrapped = wrap(inner, "UNKNOWN", { suggestion: "稍后再试" });

    // 原 code 优先
    expect(wrapped.code).toBe("HF_HUB");
    expect(wrapped.nodeId).toBe("hub-1");
    // 来自 context 的缺失字段被补充
    expect(wrapped.suggestion).toBe("稍后再试");
  });

  it("wrap 处理未知对象时回退到 Unknown error", () => {
    const wrapped = wrap({ foo: "bar" }, "VALIDATION");
    expect(wrapped.code).toBe("VALIDATION");
    expect(wrapped.message).toBe("Unknown error");
  });
});
