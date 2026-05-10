import { beforeEach, describe, expect, it } from "vitest";
import {
  createCommunityMarketRepository,
  seedCommunityTemplates,
  type CommunityMarketStorage,
} from "./communityMarket";
import type { NetworkGraph, NetworkNode } from "../types";

type DraftNode = Omit<NetworkNode, "id" | "position">;

function memoryStorage(): CommunityMarketStorage {
  const entries = new Map<string, string>();
  return {
    getItem: (key) => entries.get(key) ?? null,
    setItem: (key, value) => entries.set(key, value),
    removeItem: (key) => entries.delete(key),
  };
}

function unavailableStorage(): CommunityMarketStorage {
  return {
    getItem: () => {
      throw new Error("localStorage disabled");
    },
    setItem: () => {
      throw new Error("localStorage disabled");
    },
    removeItem: () => {
      throw new Error("localStorage disabled");
    },
  };
}

function demoGraph(): NetworkGraph {
  return {
    inputShape: [1, 3, 32, 32],
    nodes: [
      {
        id: "node-1",
        type: "Conv2d",
        params: { in_channels: 3, out_channels: 16, kernel_size: 3, stride: 1, padding: 1 },
        inputShape: null,
        outputShape: null,
        position: { x: 0, y: 0 },
      },
      {
        id: "node-2",
        type: "ReLU",
        params: {},
        inputShape: null,
        outputShape: null,
        position: { x: 180, y: 0 },
      },
    ],
    edges: [{ id: "edge-1", sourceId: "node-1", targetId: "node-2" }],
    metadata: {
      source: "manual",
      sourceRef: "unit-test",
      tags: ["demo", "cnn"],
      createdAt: 100,
      modifiedAt: 200,
    },
  };
}

describe("community market repository", () => {
  let nextId: number;

  beforeEach(() => {
    nextId = 0;
  });

  function createRepo(storage = memoryStorage(), now = 1_800_000_000_000) {
    return createCommunityMarketRepository({
      storage,
      now: () => now,
      idFactory: (prefix) => `${prefix}-${++nextId}`,
    });
  }

  it("默认加载内置 seed 模板", () => {
    const repo = createRepo();

    expect(repo.list()).toHaveLength(seedCommunityTemplates.length);
    expect(repo.list().map((template) => template.id)).toContain("seed-simple-cnn");
  });

  it("按下载数降序排序", () => {
    const repo = createRepo();

    const downloads = repo.list("downloads").map((template) => template.downloads);

    expect(downloads).toEqual([...downloads].sort((a, b) => b - a));
  });

  it("按评分降序排序", () => {
    const repo = createRepo();

    const ratings = repo.list("rating").map((template) => template.rating);

    expect(ratings).toEqual([...ratings].sort((a, b) => b - a));
  });

  it("按更新时间降序排序", () => {
    const repo = createRepo();

    const updatedAtValues = repo.list("updatedAt").map((template) => template.updatedAt);

    expect(updatedAtValues).toEqual([...updatedAtValues].sort((a, b) => b - a));
  });

  it("上传图结构时写入社区模板元数据并持久化", () => {
    const storage = memoryStorage();
    const repo = createRepo(storage);

    const uploaded = repo.upload({
      name: "测试 CNN",
      description: "用于验证上传切片",
      author: "tester",
      category: "分类",
      difficulty: "入门",
      graph: demoGraph(),
    });
    const reloaded = createRepo(storage).list("updatedAt");

    expect(uploaded.id).toBe("template-1");
    expect(uploaded.downloads).toBe(0);
    expect(uploaded.rating).toBe(0);
    expect(uploaded.metadata?.sourceRef).toBe("unit-test");
    expect(uploaded.nodes[0]).not.toHaveProperty("id");
    expect(reloaded[0]?.id).toBe(uploaded.id);
  });

  it("使用模板会增加下载数并返回可应用的图结构", () => {
    const repo = createRepo();
    const before = repo.getById("seed-simple-cnn");

    const graph = repo.downloadTemplate("seed-simple-cnn");
    const after = repo.getById("seed-simple-cnn");

    expect(graph.inputShape).toEqual(before?.inputShape);
    expect((graph.nodes[0] as DraftNode | undefined)?.type).toBe("Conv2d");
    expect(after?.downloads).toBe((before?.downloads ?? 0) + 1);
  });

  it("Fork 模板会增加 fork 计数并生成带父级关系的新模板", () => {
    const repo = createRepo();
    const before = repo.getById("seed-simple-cnn");

    const forked = repo.forkTemplate("seed-simple-cnn", { author: "forker" });
    const sourceAfter = repo.getById("seed-simple-cnn");

    expect(forked.id).toBe("fork-1");
    expect(forked.parentTemplateId).toBe("seed-simple-cnn");
    expect(forked.author).toBe("forker");
    expect(forked.name).toContain("Fork");
    expect(sourceAfter?.forks).toBe((before?.forks ?? 0) + 1);
  });

  it("可以给模板追加评论", () => {
    const repo = createRepo();

    const updated = repo.addComment("seed-simple-cnn", {
      author: "reviewer",
      body: "适合作为教学示例",
    });

    expect(updated.comments).toHaveLength(1);
    expect(updated.comments[0]).toMatchObject({
      id: "comment-1",
      author: "reviewer",
      body: "适合作为教学示例",
    });
  });

  it("举报模板会累计原因并进入审核状态", () => {
    const repo = createRepo();

    const reported = repo.reportTemplate("seed-simple-cnn", {
      reporter: "alice",
      reason: "参数描述不完整",
    });

    expect(reported.reports).toHaveLength(1);
    expect(reported.reports[0]?.reason).toBe("参数描述不完整");
    expect(reported.moderationStatus).toBe("under_review");
  });

  it("localStorage 不可用时回退到内存态且操作不抛错", () => {
    const repo = createRepo(unavailableStorage());

    const uploaded = repo.upload({
      name: "离线模板",
      description: "本地 fallback",
      graph: demoGraph(),
    });
    const commented = repo.addComment(uploaded.id, { author: "offline", body: "仍可演示" });

    expect(commented.comments[0]?.body).toBe("仍可演示");
    expect(repo.list().some((template) => template.id === uploaded.id)).toBe(true);
  });

  it("找不到模板时抛出明确错误", () => {
    const repo = createRepo();

    expect(() => repo.downloadTemplate("missing-template")).toThrow("Template not found");
  });
});
