import { describe, expect, it } from "vitest";
import { getInsertIndex, getListItemShift } from "./listDrag";

describe("getInsertIndex", () => {
  it("鼠标位于卡片上半部分时返回当前槽位", () => {
    expect(
      getInsertIndex({
        itemTop: 200,
        itemHeight: 100,
        pointerY: 220,
        index: 3,
      })
    ).toBe(3);
  });

  it("鼠标位于卡片下半部分时返回下一槽位", () => {
    expect(
      getInsertIndex({
        itemTop: 200,
        itemHeight: 100,
        pointerY: 280,
        index: 3,
      })
    ).toBe(4);
  });
});

describe("getListItemShift", () => {
  it("向下拖拽时让中间节点上移", () => {
    expect(getListItemShift({ index: 2, draggedIndex: 1, insertIndex: 4 })).toBe(-1);
  });

  it("向上拖拽时让中间节点下移", () => {
    expect(getListItemShift({ index: 1, draggedIndex: 3, insertIndex: 1 })).toBe(1);
  });

  it("无关节点不位移", () => {
    expect(getListItemShift({ index: 0, draggedIndex: 3, insertIndex: 1 })).toBe(0);
  });
});
