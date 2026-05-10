import { useState } from "react";
import { useHFHub } from "../../hooks/useHFHub";
import type { NetworkGraph } from "../../types";

interface HubSearchProps {
  isOpen: boolean;
  onClose: () => void;
  onGraph: (graph: NetworkGraph) => void;
}

export default function HubSearch({ isOpen, onClose, onGraph }: HubSearchProps) {
  const hub = useHFHub({ onGraph });
  const [query, setQuery] = useState("resnet");
  const [pipeline, setPipeline] = useState("");
  const [library, setLibrary] = useState("");

  if (!isOpen) return null;

  const search = async () => {
    await hub.search(query, {
      pipeline: pipeline || undefined,
      library: library || undefined,
      limit: 20,
    });
  };

  return (
    <div className="fixed inset-0 z-[100] flex items-center justify-center bg-black/70 backdrop-blur-sm">
      <section className="glass border border-orange-500/30 rounded-xl shadow-2xl w-[820px] max-w-[94vw] max-h-[88vh] overflow-hidden flex flex-col">
        <header className="px-5 py-4 border-b border-orange-500/20 flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold text-white">HuggingFace Hub</h2>
            <p className="text-xs text-gray-400">
              搜索 config.json 并导入结构，不下载大权重；私有模型 token 仅存 localStorage:nna_hf。
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="w-9 h-9 rounded-lg border border-white/10 text-gray-400 hover:text-white hover:bg-white/10"
            aria-label="关闭 HuggingFace Hub"
          >
            x
          </button>
        </header>

        <div className="border-b border-orange-500/20 p-5 space-y-3">
          <div className="grid gap-3 md:grid-cols-[1fr_150px_150px]">
            <input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter") void search();
              }}
              placeholder="搜索模型，如 resnet / vit / bert"
              className="rounded-lg bg-black/40 border border-white/10 px-3 py-2 text-sm text-white outline-none focus:border-orange-400/60"
            />
            <input
              value={pipeline}
              onChange={(event) => setPipeline(event.target.value)}
              placeholder="task filter"
              className="rounded-lg bg-black/40 border border-white/10 px-3 py-2 text-sm text-white outline-none focus:border-orange-400/60"
            />
            <input
              value={library}
              onChange={(event) => setLibrary(event.target.value)}
              placeholder="library filter"
              className="rounded-lg bg-black/40 border border-white/10 px-3 py-2 text-sm text-white outline-none focus:border-orange-400/60"
            />
          </div>
          <div className="grid gap-3 md:grid-cols-[1fr_auto_auto]">
            <input
              type="password"
              value={hub.token}
              onChange={(event) => hub.setToken(event.target.value)}
              placeholder="HF token，可选"
              className="rounded-lg bg-black/40 border border-white/10 px-3 py-2 text-sm text-white outline-none focus:border-orange-400/60"
            />
            <button
              type="button"
              onClick={search}
              disabled={hub.searching || query.trim().length === 0}
              className="px-4 py-2 text-xs font-medium rounded-lg border border-orange-500/30 text-orange-200 hover:bg-orange-500/10 disabled:opacity-40"
            >
              {hub.searching ? "搜索中..." : "搜索"}
            </button>
            <button
              type="button"
              onClick={hub.clearLocalSettings}
              className="px-4 py-2 text-xs font-medium rounded-lg border border-white/10 text-gray-300 hover:bg-white/10"
            >
              清除 token
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-auto p-5 space-y-3">
          {hub.error && (
            <div className="rounded-lg border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-200">
              {hub.error}
            </div>
          )}

          {hub.results.length === 0 && !hub.searching && (
            <div className="rounded-lg border border-white/10 bg-white/5 p-4 text-sm text-gray-400">
              还没有搜索结果。输入关键词后搜索，或直接导入 HuggingFace model id。
            </div>
          )}

          {hub.results.map((model) => (
            <article
              key={model.modelId}
              className="rounded-lg border border-white/10 bg-black/30 p-4"
            >
              <div className="flex items-start justify-between gap-4">
                <div className="min-w-0">
                  <h3 className="truncate text-sm font-semibold text-white">{model.modelId}</h3>
                  <p className="mt-1 text-xs text-gray-400">
                    {model.pipelineTag ?? "unknown-task"} / {model.libraryName ?? "unknown-lib"} / downloads {model.downloads.toLocaleString()}
                  </p>
                  <div className="mt-2 flex flex-wrap gap-1">
                    {model.tags.slice(0, 6).map((tag) => (
                      <span key={tag} className="rounded-full border border-white/10 px-2 py-0.5 text-[10px] text-gray-400">
                        {tag}
                      </span>
                    ))}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => void hub.importModel(model.modelId)}
                  disabled={hub.importing !== null}
                  className="shrink-0 px-4 py-2 text-xs font-medium rounded-lg border border-orange-500/30 text-orange-200 hover:bg-orange-500/10 disabled:opacity-40"
                >
                  {hub.importing === model.modelId ? `${hub.importStage}...` : "导入"}
                </button>
              </div>
            </article>
          ))}
        </div>
      </section>
    </div>
  );
}
