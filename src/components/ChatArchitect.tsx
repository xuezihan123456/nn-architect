import { useEffect } from "react";
import { useLLMArchitect } from "../hooks/useLLMArchitect";
import type { NetworkGraph } from "../types";

interface ChatArchitectProps {
  isOpen: boolean;
  onClose: () => void;
  onGraph: (graph: NetworkGraph) => void;
}

export default function ChatArchitect({
  isOpen,
  onClose,
  onGraph,
}: ChatArchitectProps) {
  const architect = useLLMArchitect({ onGraph });
  const { provider, setModel } = architect;

  useEffect(() => {
    setModel(provider.defaultModel);
  }, [provider.defaultModel, setModel]);

  if (!isOpen) return null;

  const generate = async () => {
    await architect.generate();
  };

  return (
    <div className="fixed inset-0 z-[100] flex items-center justify-center bg-black/70 backdrop-blur-sm">
      <section className="glass border border-purple-500/30 rounded-xl shadow-2xl w-[760px] max-w-[94vw] max-h-[88vh] overflow-hidden flex flex-col">
        <header className="px-5 py-4 border-b border-purple-500/20 flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold text-white">AI 架构师</h2>
            <p className="text-xs text-gray-400">
              BYOK 浏览器直连；输出必须通过 JSON 和 shape 校验后才会写入画布。
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="w-9 h-9 rounded-lg border border-white/10 text-gray-400 hover:text-white hover:bg-white/10"
            aria-label="关闭 AI 架构师"
          >
            x
          </button>
        </header>

        <div className="flex-1 overflow-auto p-5 space-y-4">
          <div className="grid gap-3 md:grid-cols-3">
            <label className="space-y-2 text-xs text-gray-400">
              Provider
              <select
                value={architect.providerId}
                onChange={(event) => architect.setProviderId(event.target.value as typeof architect.providerId)}
                className="w-full rounded-lg bg-black/40 border border-white/10 px-3 py-2 text-sm text-white"
              >
                <option value="claude">Claude</option>
                <option value="openai">OpenAI</option>
                <option value="ollama">Ollama</option>
              </select>
            </label>
            <label className="space-y-2 text-xs text-gray-400">
              Model
              <select
                value={architect.model}
                onChange={(event) => architect.setModel(event.target.value)}
                className="w-full rounded-lg bg-black/40 border border-white/10 px-3 py-2 text-sm text-white"
              >
                {architect.provider.models.map((model) => (
                  <option key={model} value={model}>
                    {model}
                  </option>
                ))}
              </select>
            </label>
            <label className="space-y-2 text-xs text-gray-400">
              API key
              <input
                type="password"
                value={architect.apiKey}
                onChange={(event) => architect.setApiKey(event.target.value)}
                placeholder={architect.providerId === "ollama" ? "Ollama 不需要" : "仅存 localStorage:nna_lk"}
                className="w-full rounded-lg bg-black/40 border border-white/10 px-3 py-2 text-sm text-white outline-none focus:border-purple-400/60"
              />
            </label>
          </div>

          <textarea
            value={architect.prompt}
            onChange={(event) => architect.setPrompt(event.target.value)}
            placeholder="例如：我要做猫狗二分类，输入 224x224 RGB，输出 2 类，参数小于 5M，目标 iPhone 实时。"
            className="min-h-[150px] w-full resize-none rounded-lg border border-purple-500/20 bg-black/50 p-4 text-sm leading-relaxed text-gray-200 outline-none focus:border-purple-400/60"
          />

          {architect.streamText && (
            <div className="rounded-lg border border-white/10 bg-black/40 p-3 text-xs text-gray-300 whitespace-pre-wrap">
              {architect.streamText}
            </div>
          )}

          {architect.result && (
            <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs text-emerald-100">
              <div className="font-medium">已生成 {architect.result.graph.nodes.length} 层网络</div>
              {architect.result.explanation && <p className="mt-1 text-emerald-100/80">{architect.result.explanation}</p>}
            </div>
          )}

          {architect.error && (
            <div className="rounded-lg border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-200">
              {architect.error}
            </div>
          )}
        </div>

        <footer className="px-5 py-4 border-t border-purple-500/20 flex justify-between gap-3">
          <button
            type="button"
            onClick={architect.clearLocalSettings}
            className="px-4 py-2 text-xs font-medium rounded-lg border border-white/10 text-gray-300 hover:bg-white/10"
          >
            清除本地 key
          </button>
          <button
            type="button"
            onClick={generate}
            disabled={architect.running || architect.prompt.trim().length === 0}
            className="tech-button px-5 py-2 text-xs font-semibold text-white rounded-lg disabled:opacity-40 disabled:cursor-not-allowed"
          >
            {architect.running ? "生成中..." : "生成并应用"}
          </button>
        </footer>
      </section>
    </div>
  );
}
