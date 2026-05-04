import { describe, expect, it } from "vitest";
import {
  APP_TEXT,
  getBlockTemplateMeta,
  getLayerDisplayMeta,
  getLayerVisualLabel,
} from "./uiText";

describe("uiText", () => {
  it("提供关键界面的中文文案", () => {
    expect(APP_TEXT.title).toBe("神经网络架构台");
    expect(APP_TEXT.listView).toBe("列表视图");
    expect(APP_TEXT.visualView).toBe("全息视图");
  });

  it("为层类型提供中文展示名和说明", () => {
    expect(getLayerDisplayMeta("Conv2d")).toEqual({
      displayName: "二维卷积",
      description: "提取二维空间特征的卷积层",
    });
  });

  it("为 visual 视图提供中文标签", () => {
    expect(getLayerVisualLabel("MultiHeadAttention")).toBe("多头注意力");
  });

  it("为模板提供中文名称和说明", () => {
    expect(getBlockTemplateMeta("classifierHead")).toEqual({
      name: "分类头",
      description: "自适应池化、展平和最终线性分类器",
    });
  });
});
