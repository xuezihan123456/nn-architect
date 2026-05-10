import type { GraphMetadata, NetworkEdge, NetworkGraph, NetworkNode, Shape } from "../types";

export type CommunityTemplateNode = Omit<NetworkNode, "id" | "position">;
export type CommunitySortBy = "downloads" | "rating" | "updatedAt";
export type ModerationStatus = "published" | "under_review" | "rejected";
export type BackendSyncStatus = "local-only" | "synced" | "sync-error";

export interface CommunityMarketStorage {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

export interface CommunityTemplateGraph {
  nodes: CommunityTemplateNode[];
  edges: NetworkEdge[];
  inputShape: Shape;
  metadata?: GraphMetadata;
}

export interface CommunityComment {
  id: string;
  author: string;
  body: string;
  createdAt: number;
}

export interface CommunityReport {
  id: string;
  reporter: string;
  reason: string;
  createdAt: number;
}

export interface CommunityTemplate {
  id: string;
  name: string;
  description: string;
  category: string;
  difficulty: string;
  tags: string[];
  inputShape: Shape;
  nodes: CommunityTemplateNode[];
  edges: NetworkEdge[];
  author: string;
  downloads: number;
  forks: number;
  rating: number;
  ratingCount: number;
  createdAt: number;
  updatedAt: number;
  comments: CommunityComment[];
  reports: CommunityReport[];
  moderationStatus: ModerationStatus;
  backendSyncStatus: BackendSyncStatus;
  metadata?: GraphMetadata;
  parentTemplateId?: string;
}

export interface CommunityTemplateUpload {
  name: string;
  description: string;
  author?: string;
  category?: string;
  difficulty?: string;
  tags?: string[];
  graph: NetworkGraph | CommunityTemplateGraph;
}

export interface CommunityMarketRepository {
  list(sortBy?: CommunitySortBy): CommunityTemplate[];
  getById(id: string): CommunityTemplate | undefined;
  upload(input: CommunityTemplateUpload): CommunityTemplate;
  downloadTemplate(id: string): CommunityTemplateGraph;
  forkTemplate(id: string, options?: { author?: string }): CommunityTemplate;
  addComment(id: string, input: { author?: string; body: string }): CommunityTemplate;
  reportTemplate(id: string, input: { reporter?: string; reason: string }): CommunityTemplate;
}

export interface CommunityMarketAdapter {
  loadTemplates(): CommunityTemplate[] | null;
  saveTemplates(templates: readonly CommunityTemplate[]): void;
}

export interface CreateCommunityMarketRepositoryOptions {
  adapter?: CommunityMarketAdapter;
  storage?: CommunityMarketStorage | null;
  storageKey?: string;
  now?: () => number;
  idFactory?: (prefix: string) => string;
  seedTemplates?: readonly CommunityTemplate[];
}

const MARKET_STORAGE_KEY = "nn-architect:community-market:v1";
const DEFAULT_AUTHOR = "本地用户";

function createTemplate(
  template: Omit<CommunityTemplate, "comments" | "reports" | "moderationStatus" | "backendSyncStatus">
): CommunityTemplate {
  return {
    ...template,
    comments: [],
    reports: [],
    moderationStatus: "published",
    backendSyncStatus: "local-only",
  };
}

export const seedCommunityTemplates: CommunityTemplate[] = [
  createTemplate({
    id: "seed-simple-cnn",
    name: "简易 CNN 分类器",
    description: "适合 MNIST/CIFAR-10 入门演示的基础卷积网络。",
    category: "分类",
    difficulty: "入门",
    tags: ["CNN", "分类", "入门"],
    inputShape: [1, 3, 32, 32],
    author: "NN-Architect Team",
    downloads: 482,
    forks: 37,
    rating: 4.8,
    ratingCount: 92,
    createdAt: 1_700_000_000_000,
    updatedAt: 1_708_640_000_000,
    nodes: [
      {
        type: "Conv2d",
        params: { in_channels: 3, out_channels: 32, kernel_size: 3, stride: 1, padding: 1 },
        inputShape: null,
        outputShape: null,
      },
      { type: "ReLU", params: {}, inputShape: null, outputShape: null },
      {
        type: "MaxPool2d",
        params: { kernel_size: 2, stride: 2, padding: 0 },
        inputShape: null,
        outputShape: null,
      },
      {
        type: "Conv2d",
        params: { in_channels: 32, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 },
        inputShape: null,
        outputShape: null,
      },
      { type: "ReLU", params: {}, inputShape: null, outputShape: null },
      {
        type: "MaxPool2d",
        params: { kernel_size: 2, stride: 2, padding: 0 },
        inputShape: null,
        outputShape: null,
      },
      {
        type: "Flatten",
        params: { start_dim: 1, end_dim: -1 },
        inputShape: null,
        outputShape: null,
      },
      {
        type: "Linear",
        params: { in_features: 4096, out_features: 10 },
        inputShape: null,
        outputShape: null,
      },
    ],
    edges: [],
    metadata: {
      source: "manual",
      sourceRef: "seed/simple-cnn",
      tags: ["CNN", "classification"],
      createdAt: 1_700_000_000_000,
      modifiedAt: 1_708_640_000_000,
    },
  }),
  createTemplate({
    id: "seed-residual-block",
    name: "ResNet 残差块",
    description: "两个 3x3 卷积与跳连结构，用于演示 DAG 分支思想。",
    category: "构建块",
    difficulty: "进阶",
    tags: ["ResNet", "残差", "DAG"],
    inputShape: [1, 64, 56, 56],
    author: "NN-Architect Team",
    downloads: 356,
    forks: 51,
    rating: 4.9,
    ratingCount: 74,
    createdAt: 1_702_592_000_000,
    updatedAt: 1_717_280_000_000,
    nodes: [
      {
        type: "Conv2d",
        params: { in_channels: 64, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 },
        inputShape: null,
        outputShape: null,
      },
      {
        type: "BatchNorm2d",
        params: { num_features: 64 },
        inputShape: null,
        outputShape: null,
      },
      { type: "ReLU", params: {}, inputShape: null, outputShape: null },
      {
        type: "Conv2d",
        params: { in_channels: 64, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 },
        inputShape: null,
        outputShape: null,
      },
      {
        type: "BatchNorm2d",
        params: { num_features: 64 },
        inputShape: null,
        outputShape: null,
      },
      {
        type: "Merge",
        params: { mode: "add", dim: 1 },
        inputShape: null,
        outputShape: null,
      },
      { type: "ReLU", params: {}, inputShape: null, outputShape: null },
    ],
    edges: [],
    metadata: {
      source: "manual",
      sourceRef: "seed/residual-block",
      tags: ["resnet", "dag"],
      createdAt: 1_702_592_000_000,
      modifiedAt: 1_717_280_000_000,
    },
  }),
  createTemplate({
    id: "seed-transformer-encoder",
    name: "Transformer 编码器块",
    description: "多头注意力与前馈层组合，适合序列建模原型。",
    category: "序列",
    difficulty: "高级",
    tags: ["Transformer", "注意力", "NLP"],
    inputShape: [1, 10, 512],
    author: "NN-Architect Team",
    downloads: 291,
    forks: 28,
    rating: 4.6,
    ratingCount: 48,
    createdAt: 1_705_184_000_000,
    updatedAt: 1_725_920_000_000,
    nodes: [
      {
        type: "MultiHeadAttention",
        params: { embed_dim: 512, num_heads: 8, dropout: 0.1 },
        inputShape: null,
        outputShape: null,
      },
      { type: "Dropout", params: { p: 0.1 }, inputShape: null, outputShape: null },
      {
        type: "Linear",
        params: { in_features: 512, out_features: 2048 },
        inputShape: null,
        outputShape: null,
      },
      { type: "ReLU", params: {}, inputShape: null, outputShape: null },
      { type: "Dropout", params: { p: 0.1 }, inputShape: null, outputShape: null },
      {
        type: "Linear",
        params: { in_features: 2048, out_features: 512 },
        inputShape: null,
        outputShape: null,
      },
    ],
    edges: [],
    metadata: {
      source: "manual",
      sourceRef: "seed/transformer-encoder",
      tags: ["transformer", "nlp"],
      createdAt: 1_705_184_000_000,
      modifiedAt: 1_725_920_000_000,
    },
  }),
];

export function sortCommunityTemplates(
  templates: readonly CommunityTemplate[],
  sortBy: CommunitySortBy = "updatedAt"
): CommunityTemplate[] {
  const sorted = [...templates];
  const sorters: Record<CommunitySortBy, (left: CommunityTemplate, right: CommunityTemplate) => number> = {
    downloads: (left, right) => right.downloads - left.downloads || right.updatedAt - left.updatedAt,
    rating: (left, right) => right.rating - left.rating || right.ratingCount - left.ratingCount,
    updatedAt: (left, right) => right.updatedAt - left.updatedAt,
  };
  return sorted.sort(sorters[sortBy]);
}

export function createLocalStorageCommunityMarketAdapter(
  storage: CommunityMarketStorage | null = resolveBrowserStorage(),
  storageKey = MARKET_STORAGE_KEY
): CommunityMarketAdapter {
  return {
    loadTemplates() {
      if (!storage) return null;

      try {
        const raw = storage.getItem(storageKey);
        if (!raw) return null;

        const parsed = JSON.parse(raw) as unknown;
        return Array.isArray(parsed) ? (parsed as CommunityTemplate[]) : null;
      } catch {
        return null;
      }
    },
    saveTemplates(templates) {
      if (!storage) return;

      try {
        storage.setItem(storageKey, JSON.stringify(templates));
      } catch {
        return;
      }
    },
  };
}

export function createCommunityMarketRepository(
  options: CreateCommunityMarketRepositoryOptions = {}
): CommunityMarketRepository {
  const adapter =
    options.adapter ?? createLocalStorageCommunityMarketAdapter(options.storage, options.storageKey);
  const now = options.now ?? Date.now;
  const idFactory = options.idFactory ?? defaultIdFactory;
  const seeds = options.seedTemplates ?? seedCommunityTemplates;
  let templates = cloneTemplates(adapter.loadTemplates() ?? seeds);

  function persist() {
    adapter.saveTemplates(cloneTemplates(templates));
  }

  function findTemplateIndex(id: string) {
    const index = templates.findIndex((template) => template.id === id);
    if (index === -1) {
      throw new Error(`Template not found: ${id}`);
    }
    return index;
  }

  function updateTemplate(id: string, updater: (template: CommunityTemplate) => CommunityTemplate) {
    const index = findTemplateIndex(id);
    const nextTemplate = updater(cloneTemplate(templates[index]));
    templates = templates.map((template, templateIndex) =>
      templateIndex === index ? nextTemplate : template
    );
    persist();
    return cloneTemplate(nextTemplate);
  }

  return {
    list(sortBy = "updatedAt") {
      return cloneTemplates(sortCommunityTemplates(templates, sortBy));
    },
    getById(id) {
      const template = templates.find((candidate) => candidate.id === id);
      return template ? cloneTemplate(template) : undefined;
    },
    upload(input) {
      const timestamp = now();
      const graph = normalizeGraph(input.graph);
      const tags = input.tags ?? graph.metadata?.tags ?? ["社区模板"];
      const template: CommunityTemplate = {
        id: idFactory("template"),
        name: input.name.trim(),
        description: input.description.trim(),
        category: input.category ?? "社区",
        difficulty: input.difficulty ?? "自定义",
        tags: [...tags],
        inputShape: [...graph.inputShape],
        nodes: cloneNodes(graph.nodes),
        edges: cloneEdges(graph.edges),
        author: input.author ?? DEFAULT_AUTHOR,
        downloads: 0,
        forks: 0,
        rating: 0,
        ratingCount: 0,
        createdAt: timestamp,
        updatedAt: timestamp,
        comments: [],
        reports: [],
        moderationStatus: "published",
        backendSyncStatus: "local-only",
        metadata: {
          ...graph.metadata,
          tags: [...tags],
          createdAt: graph.metadata?.createdAt ?? timestamp,
          modifiedAt: timestamp,
        },
      };

      templates = [template, ...templates];
      persist();
      return cloneTemplate(template);
    },
    downloadTemplate(id) {
      const template = updateTemplate(id, (current) => ({
        ...current,
        downloads: current.downloads + 1,
      }));
      return templateToGraph(template);
    },
    forkTemplate(id, optionsForFork = {}) {
      const timestamp = now();
      const sourceIndex = findTemplateIndex(id);
      const source = cloneTemplate(templates[sourceIndex]);
      const updatedSource: CommunityTemplate = {
        ...source,
        forks: source.forks + 1,
      };
      const forked: CommunityTemplate = {
        ...source,
        id: idFactory("fork"),
        name: `${source.name} Fork`,
        author: optionsForFork.author ?? DEFAULT_AUTHOR,
        downloads: 0,
        forks: 0,
        rating: 0,
        ratingCount: 0,
        createdAt: timestamp,
        updatedAt: timestamp,
        comments: [],
        reports: [],
        moderationStatus: "published",
        backendSyncStatus: "local-only",
        parentTemplateId: source.id,
        metadata: {
          ...source.metadata,
          parentArchitecture: source.id,
          modifiedAt: timestamp,
        },
      };

      templates = [
        ...templates.slice(0, sourceIndex),
        updatedSource,
        forked,
        ...templates.slice(sourceIndex + 1),
      ];
      persist();
      return cloneTemplate(forked);
    },
    addComment(id, input) {
      return updateTemplate(id, (template) => ({
        ...template,
        comments: [
          ...template.comments,
          {
            id: idFactory("comment"),
            author: input.author ?? DEFAULT_AUTHOR,
            body: input.body.trim(),
            createdAt: now(),
          },
        ],
        updatedAt: now(),
      }));
    },
    reportTemplate(id, input) {
      return updateTemplate(id, (template) => ({
        ...template,
        reports: [
          ...template.reports,
          {
            id: idFactory("report"),
            reporter: input.reporter ?? DEFAULT_AUTHOR,
            reason: input.reason.trim(),
            createdAt: now(),
          },
        ],
        moderationStatus: "under_review",
        updatedAt: now(),
      }));
    },
  };
}

function normalizeGraph(graph: NetworkGraph | CommunityTemplateGraph): CommunityTemplateGraph {
  return {
    nodes: cloneNodes(graph.nodes.map(toTemplateNode)),
    edges: cloneEdges(graph.edges),
    inputShape: [...graph.inputShape],
    metadata: graph.metadata ? { ...graph.metadata } : undefined,
  };
}

function toTemplateNode(node: NetworkNode | CommunityTemplateNode): CommunityTemplateNode {
  const source = node as NetworkNode;
  return {
    type: source.type,
    params: deepClone(source.params),
    inputShape: source.inputShape ? [...source.inputShape] : null,
    outputShape: source.outputShape ? [...source.outputShape] : null,
  } as CommunityTemplateNode;
}

function templateToGraph(template: CommunityTemplate): CommunityTemplateGraph {
  return {
    nodes: cloneNodes(template.nodes),
    edges: cloneEdges(template.edges),
    inputShape: [...template.inputShape],
    metadata: template.metadata ? { ...template.metadata } : undefined,
  };
}

function resolveBrowserStorage(): CommunityMarketStorage | null {
  try {
    return typeof window === "undefined" ? null : window.localStorage;
  } catch {
    return null;
  }
}

function defaultIdFactory(prefix: string) {
  const randomId =
    typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(36).slice(2)}`;
  return `${prefix}-${randomId}`;
}

function cloneTemplates(templatesToClone: readonly CommunityTemplate[]) {
  return templatesToClone.map(cloneTemplate);
}

function cloneTemplate(template: CommunityTemplate) {
  return deepClone(template);
}

function cloneNodes(nodes: readonly CommunityTemplateNode[]) {
  return nodes.map((node) => toTemplateNode(node));
}

function cloneEdges(edges: readonly NetworkEdge[]): NetworkEdge[] {
  return edges.map((edge) => ({ ...edge }));
}

function deepClone<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}
