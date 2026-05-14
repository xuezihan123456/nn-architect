import { describe, expect, it } from "vitest";
import { NNAError } from "../errors";
import { getBannerFields } from "./ErrorBanner";

// TODO: 渲染测试已跳过 —— 项目未安装 @testing-library/react。
// 若后续引入 @testing-library/react + jsdom，可补充：
//   - error=null 时不渲染任何内容
//   - 点击关闭按钮触发 onDismiss
//   - 点击 "跳转到节点" 触发 onJumpToNode(nodeId)
//   - docsUrl 渲染为 <a target="_blank" rel="noopener noreferrer">

describe("ErrorBanner / getBannerFields", () => {
  it("从 NNAError 提取 code/message/suggestion/nodeId/docsUrl", () => {
    const err = new NNAError("SHAPE_MISMATCH", "形状不匹配", {
      nodeId: "n-1",
      suggestion: "调整通道数",
      docsUrl: "https://example.com/docs",
    });

    const fields = getBannerFields(err);
    expect(fields).toEqual({
      code: "SHAPE_MISMATCH",
      message: "形状不匹配",
      suggestion: "调整通道数",
      nodeId: "n-1",
      docsUrl: "https://example.com/docs",
    });
  });

  it("从普通 Error 回退为 code='UNKNOWN'", () => {
    const fields = getBannerFields(new Error("oops"));
    expect(fields.code).toBe("UNKNOWN");
    expect(fields.message).toBe("oops");
    expect(fields.suggestion).toBeUndefined();
    expect(fields.nodeId).toBeUndefined();
    expect(fields.docsUrl).toBeUndefined();
  });

  it("空 message 的 Error 回退为 'Unknown error'", () => {
    const fields = getBannerFields(new Error(""));
    expect(fields.code).toBe("UNKNOWN");
    expect(fields.message).toBe("Unknown error");
  });

  it("NNAError 仅有 code 与 message 时其余字段为 undefined", () => {
    const err = new NNAError("VALIDATION", "无效配置");
    const fields = getBannerFields(err);
    expect(fields.code).toBe("VALIDATION");
    expect(fields.message).toBe("无效配置");
    expect(fields.nodeId).toBeUndefined();
    expect(fields.docsUrl).toBeUndefined();
    expect(fields.suggestion).toBeUndefined();
  });
});
