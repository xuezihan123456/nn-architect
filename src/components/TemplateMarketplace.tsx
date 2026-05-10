import { useMemo, useState } from "react";
import {
  createCommunityMarketRepository,
  type CommunitySortBy,
  type CommunityTemplate,
  type CommunityTemplateGraph,
  type ModerationStatus,
} from "../community/communityMarket";
import { TEMPLATE_TEXT } from "../utils/uiText";
import type { NetworkEdge, NetworkNode, Shape } from "../types";

const communityMarket = createCommunityMarketRepository();
const ALL_CATEGORIES = "全部";

const SORT_OPTIONS: Array<{ value: CommunitySortBy; label: string }> = [
  { value: "updatedAt", label: "最近更新" },
  { value: "downloads", label: "下载最多" },
  { value: "rating", label: "评分最高" },
];

const DEMO_UPLOAD_GRAPH: CommunityTemplateGraph = {
  inputShape: [1, 3, 64, 64],
  nodes: [
    {
      type: "Conv2d",
      params: { in_channels: 3, out_channels: 24, kernel_size: 5, stride: 1, padding: 2 },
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
      params: { in_features: 24 * 32 * 32, out_features: 5 },
      inputShape: null,
      outputShape: null,
    },
  ],
  edges: [],
  metadata: {
    source: "manual",
    sourceRef: "template-marketplace-demo",
    tags: ["demo", "cnn", "local"],
  },
};

const difficultyColors: Record<string, string> = {
  入门: "bg-emerald-500/15 text-emerald-300 border-emerald-500/20",
  进阶: "bg-amber-500/15 text-amber-300 border-amber-500/20",
  高级: "bg-rose-500/15 text-rose-300 border-rose-500/20",
  自定义: "bg-cyan-500/15 text-cyan-300 border-cyan-500/20",
};

const moderationStyles: Record<ModerationStatus, { label: string; className: string }> = {
  published: {
    label: "已发布",
    className: "border-emerald-500/20 bg-emerald-500/10 text-emerald-300",
  },
  under_review: {
    label: "审核中",
    className: "border-amber-500/20 bg-amber-500/10 text-amber-300",
  },
  rejected: {
    label: "已下架",
    className: "border-rose-500/20 bg-rose-500/10 text-rose-300",
  },
};

interface TemplateMarketplaceProps {
  isOpen: boolean;
  onClose: () => void;
  onApply: (
    nodes: Omit<NetworkNode, "id" | "position">[],
    edges: NetworkEdge[],
    inputShape: Shape
  ) => void;
}

export default function TemplateMarketplace({ isOpen, onClose, onApply }: TemplateMarketplaceProps) {
  const [sortBy, setSortBy] = useState<CommunitySortBy>("updatedAt");
  const [filter, setFilter] = useState(ALL_CATEGORIES);
  const [templates, setTemplates] = useState<CommunityTemplate[]>(() =>
    communityMarket.list("updatedAt")
  );
  const [commentDrafts, setCommentDrafts] = useState<Record<string, string>>({});
  const [statusMessage, setStatusMessage] = useState("localStorage demo · CommunityMarketAdapter ready");

  const categories = useMemo(
    () => [ALL_CATEGORIES, ...Array.from(new Set(templates.map((template) => template.category)))],
    [templates]
  );
  const filteredTemplates = useMemo(
    () =>
      filter === ALL_CATEGORIES
        ? templates
        : templates.filter((template) => template.category === filter),
    [filter, templates]
  );

  if (!isOpen) return null;

  function refresh(nextSortBy = sortBy) {
    setTemplates(communityMarket.list(nextSortBy));
  }

  function handleSortChange(nextSortBy: CommunitySortBy) {
    setSortBy(nextSortBy);
    refresh(nextSortBy);
  }

  function handlePublishDemo() {
    const uploaded = communityMarket.upload({
      name: `本地示例模板 ${new Date().toLocaleTimeString("zh-CN", { hour12: false })}`,
      description: "浏览器内发布的演示 CNN，可 Fork、评论和举报。",
      author: "本地用户",
      category: "社区",
      difficulty: "自定义",
      graph: DEMO_UPLOAD_GRAPH,
    });
    setSortBy("updatedAt");
    setFilter(ALL_CATEGORIES);
    refresh("updatedAt");
    setStatusMessage(`已发布：${uploaded.name}`);
  }

  function handleUseTemplate(template: CommunityTemplate) {
    const graph = communityMarket.downloadTemplate(template.id);
    refresh();
    onApply(graph.nodes, graph.edges, graph.inputShape);
    onClose();
  }

  function handleForkTemplate(template: CommunityTemplate) {
    const forked = communityMarket.forkTemplate(template.id, { author: "本地用户" });
    setSortBy("updatedAt");
    setFilter(ALL_CATEGORIES);
    refresh("updatedAt");
    setStatusMessage(`已 Fork：${forked.name}`);
  }

  function handleComment(template: CommunityTemplate) {
    const body = commentDrafts[template.id]?.trim();
    if (!body) return;

    communityMarket.addComment(template.id, { author: "本地访客", body });
    setCommentDrafts((current) => ({ ...current, [template.id]: "" }));
    refresh();
    setStatusMessage(`已评论：${template.name}`);
  }

  function handleReport(template: CommunityTemplate) {
    const reported = communityMarket.reportTemplate(template.id, {
      reporter: "本地访客",
      reason: "演示举报：需要人工复核模板描述",
    });
    refresh();
    setStatusMessage(`已进入审核：${reported.name}`);
  }

  return (
    <div className="fixed inset-0 z-[100] flex items-center justify-center bg-black/60 p-4 backdrop-blur-sm">
      <div className="glass flex max-h-[86vh] w-[980px] max-w-[96vw] flex-col overflow-hidden rounded-2xl border border-purple-500/30 shadow-[0_0_40px_rgba(191,0,255,0.15)]">
        <div className="flex items-center justify-between gap-3 border-b border-purple-500/20 px-6 py-4">
          <div>
            <h3 className="text-base font-bold tracking-wider text-purple-200">
              {TEMPLATE_TEXT.title}
            </h3>
            <p className="mt-1 text-[11px] text-gray-500">{statusMessage}</p>
          </div>
          <button
            onClick={onClose}
            className="flex h-8 w-8 items-center justify-center rounded border border-white/10 text-gray-400 transition-colors hover:border-red-500/40 hover:bg-red-500/10 hover:text-red-300"
            aria-label="关闭模板市场"
          >
            <svg className="h-4 w-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
            </svg>
          </button>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/5 px-6 py-3">
          <div className="flex flex-wrap gap-2">
            {categories.map((category) => (
              <button
                key={category}
                onClick={() => setFilter(category)}
                className={`rounded-full border px-3 py-1 text-xs transition-colors ${
                  filter === category
                    ? "border-purple-500/50 bg-purple-500/25 text-purple-200"
                    : "border-transparent text-gray-500 hover:border-white/10 hover:text-gray-300"
                }`}
              >
                {category}
              </button>
            ))}
          </div>
          <div className="flex items-center gap-2">
            <select
              value={sortBy}
              onChange={(event) => handleSortChange(event.target.value as CommunitySortBy)}
              className="rounded-lg border border-white/10 bg-black/40 px-3 py-1.5 text-xs text-gray-200 outline-none transition-colors hover:border-cyan-500/30"
              aria-label="模板排序"
            >
              {SORT_OPTIONS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
            <button
              onClick={handlePublishDemo}
              className="rounded-lg border border-cyan-500/30 bg-cyan-500/15 px-3 py-1.5 text-xs font-medium text-cyan-200 transition-colors hover:bg-cyan-500/25"
            >
              发布示例模板
            </button>
          </div>
        </div>

        <div className="grid flex-1 grid-cols-1 gap-3 overflow-y-auto p-4 lg:grid-cols-2">
          {filteredTemplates.map((template) => (
            <TemplateCard
              key={template.id}
              template={template}
              commentDraft={commentDrafts[template.id] ?? ""}
              onCommentDraftChange={(body) =>
                setCommentDrafts((current) => ({ ...current, [template.id]: body }))
              }
              onComment={() => handleComment(template)}
              onFork={() => handleForkTemplate(template)}
              onReport={() => handleReport(template)}
              onUse={() => handleUseTemplate(template)}
            />
          ))}
        </div>
      </div>
    </div>
  );
}

interface TemplateCardProps {
  template: CommunityTemplate;
  commentDraft: string;
  onCommentDraftChange: (body: string) => void;
  onComment: () => void;
  onFork: () => void;
  onReport: () => void;
  onUse: () => void;
}

function TemplateCard({
  template,
  commentDraft,
  onCommentDraftChange,
  onComment,
  onFork,
  onReport,
  onUse,
}: TemplateCardProps) {
  const moderation = moderationStyles[template.moderationStatus];
  const latestComments = template.comments.slice(-2);

  return (
    <div className="glass-dark rounded-xl border border-white/5 p-4 transition-colors hover:border-purple-500/30">
      <div className="mb-3 flex items-start justify-between gap-3">
        <div className="min-w-0">
          <h4 className="truncate text-sm font-semibold text-white">{template.name}</h4>
          <p className="mt-1 line-clamp-2 text-xs leading-5 text-gray-400">{template.description}</p>
        </div>
        <span
          className={`shrink-0 rounded-full border px-2 py-0.5 text-[10px] ${
            difficultyColors[template.difficulty] ?? difficultyColors["自定义"]
          }`}
        >
          {template.difficulty}
        </span>
      </div>

      <div className="mb-3 grid grid-cols-4 gap-2 text-[11px] text-gray-400">
        <Metric label="下载" value={template.downloads.toLocaleString("zh-CN")} />
        <Metric label="Fork" value={template.forks.toLocaleString("zh-CN")} />
        <Metric label="评分" value={template.rating ? template.rating.toFixed(1) : "暂无"} />
        <Metric label="评论" value={template.comments.length.toString()} />
      </div>

      <div className="mb-3 flex flex-wrap items-center gap-1.5">
        <span className={`rounded-full border px-2 py-0.5 text-[10px] ${moderation.className}`}>
          {moderation.label}
        </span>
        {template.tags.map((tag) => (
          <span key={tag} className="rounded bg-gray-800 px-1.5 py-0.5 text-[10px] text-gray-400">
            {tag}
          </span>
        ))}
      </div>

      <div className="mb-3 min-h-[44px] rounded-lg border border-white/5 bg-black/20 px-3 py-2">
        {latestComments.length > 0 ? (
          <div className="space-y-1">
            {latestComments.map((comment) => (
              <p key={comment.id} className="text-[11px] leading-4 text-gray-400">
                <span className="text-gray-300">{comment.author}：</span>
                {comment.body}
              </p>
            ))}
          </div>
        ) : (
          <p className="text-[11px] text-gray-600">暂无评论</p>
        )}
      </div>

      <div className="mb-3 flex gap-2">
        <input
          value={commentDraft}
          onChange={(event) => onCommentDraftChange(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") onComment();
          }}
          className="min-w-0 flex-1 rounded-lg border border-white/10 bg-black/30 px-3 py-1.5 text-xs text-gray-200 outline-none transition-colors placeholder:text-gray-600 focus:border-cyan-500/40"
          placeholder="写评论..."
          aria-label={`评论 ${template.name}`}
        />
        <button
          onClick={onComment}
          className="rounded-lg border border-white/10 px-3 py-1.5 text-xs text-gray-300 transition-colors hover:border-cyan-500/30 hover:text-cyan-200"
        >
          评论
        </button>
      </div>

      <div className="flex items-center justify-between gap-2">
        <button
          onClick={onReport}
          className="rounded-lg border border-amber-500/20 px-3 py-1.5 text-xs text-amber-300 transition-colors hover:bg-amber-500/10"
        >
          举报
        </button>
        <div className="flex gap-2">
          <button
            onClick={onFork}
            className="rounded-lg border border-white/10 px-3 py-1.5 text-xs text-gray-300 transition-colors hover:border-purple-500/30 hover:text-purple-200"
          >
            Fork
          </button>
          <button
            onClick={onUse}
            className="rounded-lg bg-gradient-to-r from-purple-500/35 to-cyan-500/30 px-3 py-1.5 text-xs font-medium text-white transition-all hover:from-purple-500/50 hover:to-cyan-500/45"
          >
            {TEMPLATE_TEXT.apply}
          </button>
        </div>
      </div>
    </div>
  );
}

interface MetricProps {
  label: string;
  value: string;
}

function Metric({ label, value }: MetricProps) {
  return (
    <div className="rounded-lg border border-white/5 bg-black/20 px-2 py-1.5">
      <div className="text-[10px] text-gray-600">{label}</div>
      <div className="truncate text-xs font-medium text-gray-200">{value}</div>
    </div>
  );
}
