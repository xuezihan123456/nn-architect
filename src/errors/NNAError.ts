/**
 * NN-Architect 统一错误类型。
 *
 * 所有模块抛出错误时应使用 NNAError 并提供错误码与可选的上下文（节点 id、修复建议、文档链接）。
 * 这样上层 UI（ErrorBanner）可以一致地展示错误，并提供“跳转到节点”和“查看文档”等操作。
 */

export type NNAErrorCode =
  | "PARSE_FAILED"
  | "SHAPE_MISMATCH"
  | "UNSUPPORTED_LAYER"
  | "RUNTIME_INIT"
  | "EXPORT_FAILED"
  | "LLM_PROVIDER"
  | "HF_HUB"
  | "VALIDATION"
  | "UNKNOWN";

export interface NNAErrorContext {
  nodeId?: string;
  suggestion?: string;
  docsUrl?: string;
  cause?: unknown;
}

export interface NNAErrorOptions extends NNAErrorContext {
  /** 标准 Error options.cause 兼容 */
  cause?: unknown;
}

export interface NNAErrorJSON {
  name: "NNAError";
  code: NNAErrorCode;
  message: string;
  nodeId?: string;
  suggestion?: string;
  docsUrl?: string;
  stack?: string;
  cause?: unknown;
}

export class NNAError extends Error {
  readonly name = "NNAError" as const;
  readonly code: NNAErrorCode;
  readonly nodeId?: string;
  readonly suggestion?: string;
  readonly docsUrl?: string;
  // 重新声明以便 TS 在所有目标下都能识别
  override cause?: unknown;

  constructor(code: NNAErrorCode, message: string, options: NNAErrorOptions = {}) {
    super(message);
    this.code = code;
    this.nodeId = options.nodeId;
    this.suggestion = options.suggestion;
    this.docsUrl = options.docsUrl;
    this.cause = options.cause;

    // 维持原型链（在某些转译目标下必须）
    Object.setPrototypeOf(this, NNAError.prototype);
  }

  /** 序列化便于日志/IPC 传递 */
  toJSON(): NNAErrorJSON {
    return {
      name: "NNAError",
      code: this.code,
      message: this.message,
      nodeId: this.nodeId,
      suggestion: this.suggestion,
      docsUrl: this.docsUrl,
      stack: this.stack,
      cause: serializeCause(this.cause),
    };
  }
}

function serializeCause(cause: unknown): unknown {
  if (cause == null) return undefined;
  if (cause instanceof NNAError) return cause.toJSON();
  if (cause instanceof Error) {
    return { name: cause.name, message: cause.message, stack: cause.stack };
  }
  return cause;
}

/**
 * 将任意未知错误包装为 NNAError，保留底层错误的 stack 与 message。
 * - 若已是 NNAError，则在保留原 code 的前提下合并新的 context（不覆盖已有字段）。
 * - 若是 Error 实例，则把它的 stack 透传给包装结果。
 * - 若是字符串/其他原始值，将其用作 message。
 */
export function wrap(
  err: unknown,
  code: NNAErrorCode,
  context: NNAErrorContext = {},
): NNAError {
  if (err instanceof NNAError) {
    const merged = new NNAError(err.code, err.message, {
      nodeId: err.nodeId ?? context.nodeId,
      suggestion: err.suggestion ?? context.suggestion,
      docsUrl: err.docsUrl ?? context.docsUrl,
      cause: err.cause ?? context.cause ?? err,
    });
    if (err.stack) merged.stack = err.stack;
    return merged;
  }

  if (err instanceof Error) {
    const wrapped = new NNAError(code, err.message || err.name || "Unknown error", {
      ...context,
      cause: context.cause ?? err,
    });
    if (err.stack) wrapped.stack = err.stack;
    return wrapped;
  }

  if (typeof err === "string") {
    return new NNAError(code, err, { ...context, cause: context.cause ?? err });
  }

  const message =
    err && typeof err === "object" && "message" in err && typeof (err as { message: unknown }).message === "string"
      ? (err as { message: string }).message
      : "Unknown error";

  return new NNAError(code, message, { ...context, cause: context.cause ?? err });
}
