import { NNAError } from "../errors";

interface ErrorBannerProps {
  error: NNAError | Error | null;
  onDismiss?: () => void;
  onJumpToNode?: (nodeId: string) => void;
}

interface BannerFields {
  code: string;
  message: string;
  suggestion?: string;
  nodeId?: string;
  docsUrl?: string;
}

/** 纯函数：从 error/NNAError 提取展示字段，便于测试。 */
export function getBannerFields(error: NNAError | Error): BannerFields {
  if (error instanceof NNAError) {
    return {
      code: error.code,
      message: error.message,
      suggestion: error.suggestion,
      nodeId: error.nodeId,
      docsUrl: error.docsUrl,
    };
  }
  return {
    code: "UNKNOWN",
    message: error.message || "Unknown error",
  };
}

export default function ErrorBanner({
  error,
  onDismiss,
  onJumpToNode,
}: ErrorBannerProps) {
  if (!error) return null;

  const { code, message, suggestion, nodeId, docsUrl } = getBannerFields(error);

  return (
    <div
      role="alert"
      className="flex items-start gap-3 border border-red-500/50 bg-red-500/10
                 text-red-200 rounded-lg p-4 shadow-[0_0_20px_rgba(255,0,64,0.15)]"
    >
      <div className="flex-1 min-w-0">
        <div className="flex items-center gap-2 mb-1 flex-wrap">
          <span
            className="px-2 py-0.5 text-[10px] font-bold tracking-wider uppercase
                       rounded bg-red-500/30 text-red-100 border border-red-400/40"
          >
            {code}
          </span>
          <span className="text-sm font-semibold text-red-100 break-words">
            {message}
          </span>
        </div>

        {suggestion && (
          <p className="text-xs italic text-red-200/80 mt-1 break-words">
            {suggestion}
          </p>
        )}

        {(nodeId || docsUrl) && (
          <div className="flex items-center gap-3 mt-2 flex-wrap">
            {nodeId && onJumpToNode && (
              <button
                type="button"
                onClick={() => onJumpToNode(nodeId)}
                className="text-xs font-medium text-cyan-300 hover:text-cyan-200
                           underline underline-offset-2"
              >
                跳转到节点 ({nodeId})
              </button>
            )}
            {docsUrl && (
              <a
                href={docsUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="text-xs font-medium text-cyan-300 hover:text-cyan-200
                           underline underline-offset-2"
              >
                Docs ↗
              </a>
            )}
          </div>
        )}
      </div>

      {onDismiss && (
        <button
          type="button"
          onClick={onDismiss}
          aria-label="关闭错误"
          className="w-6 h-6 shrink-0 rounded flex items-center justify-center
                     text-red-300 hover:text-red-100 hover:bg-red-500/20 transition-colors"
        >
          <svg
            className="w-3.5 h-3.5"
            fill="none"
            stroke="currentColor"
            viewBox="0 0 24 24"
          >
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={2}
              d="M6 18L18 6M6 6l12 12"
            />
          </svg>
        </button>
      )}
    </div>
  );
}
