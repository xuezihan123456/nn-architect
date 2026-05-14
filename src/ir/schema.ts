/**
 * Single source of truth for the NN-Architect IR (NetworkGraph).
 *
 * This Zod schema mirrors the structural shape defined in `src/types/index.ts`
 * and is intended to be the canonical validation layer for graphs flowing
 * through parsers, runners, and exporters. Parser/runner/exporter modules will
 * be refactored to import from this module in a follow-up change.
 */
import { z } from "zod";

/** All known layer types — keep in sync with `src/types/index.ts` LayerType. */
export const LayerTypeSchema = z.enum([
  "Conv2d",
  "Linear",
  "MaxPool2d",
  "AdaptiveAvgPool2d",
  "BatchNorm2d",
  "Flatten",
  "Reshape",
  "MultiHeadAttention",
  "ReLU",
  "Dropout",
  "Split",
  "Merge",
  "ConvTranspose2d",
  "GroupNorm",
  "LayerNorm",
  "GELU",
  "SiLU",
  "Sigmoid",
  "Tanh",
  "AvgPool2d",
  "GlobalAvgPool2d",
  "Embedding",
  "PositionalEncoding",
  "LSTM",
  "GRU",
  "RNN",
  "Conv1d",
  "ConvTranspose1d",
  "DepthwiseConv2d",
  "SeparableConv2d",
  "ResidualAdd",
]);

/** Tensor shape: 1-4 dim positive integers. */
export const ShapeSchema = z.array(z.number().int()).min(1);

/** Canvas position for a node. */
export const PositionSchema = z.object({
  x: z.number(),
  y: z.number(),
});

/**
 * Layer parameters are heterogeneous across layer types. We accept any
 * record-like object here and rely on type-specific validators downstream
 * (e.g. shapeCalculator) to enforce per-layer invariants. Keeping this
 * permissive avoids fragmenting the IR while a follow-up adds discriminated
 * union schemas per layer type.
 */
export const LayerParamsSchema = z.record(z.string(), z.unknown());

/** A node in the network graph. */
export const NodeSchema = z.object({
  id: z.string().min(1),
  type: LayerTypeSchema,
  params: LayerParamsSchema,
  position: PositionSchema,
  // Optional cached shapes — null until shape inference has run.
  inputShape: ShapeSchema.nullable().optional(),
  outputShape: ShapeSchema.nullable().optional(),
});

/**
 * An edge connecting two nodes. Supports both the legacy `sourceId`/`targetId`
 * naming used throughout v1/v2 code and a forward-compatible
 * `from`/`to`/`fromPort`/`toPort` shape requested by the v2 roadmap. At least
 * one of the pairs must be present; consumers are expected to normalize.
 */
export const EdgeSchema = z
  .object({
    id: z.string().min(1),
    sourceId: z.string().min(1).optional(),
    targetId: z.string().min(1).optional(),
    from: z.string().min(1).optional(),
    to: z.string().min(1).optional(),
    fromPort: z.string().optional(),
    toPort: z.string().optional(),
  })
  .refine(
    (e) => (e.sourceId !== undefined && e.targetId !== undefined) || (e.from !== undefined && e.to !== undefined),
    { message: "Edge must define either {sourceId,targetId} or {from,to}" },
  );

export const GraphMetadataSchema = z.object({
  source: z.enum(["manual", "parsed", "llm", "hf-hub"]).optional(),
  sourceRef: z.string().optional(),
  parentArchitecture: z.string().optional(),
  tags: z.array(z.string()).optional(),
  createdAt: z.number().optional(),
  modifiedAt: z.number().optional(),
});

export const NetworkGraphSchema = z.object({
  nodes: z.array(NodeSchema),
  edges: z.array(EdgeSchema),
  inputShape: ShapeSchema,
  metadata: GraphMetadataSchema.optional(),
});

// ----- Inferred TypeScript types ---------------------------------------------

export type LayerType = z.infer<typeof LayerTypeSchema>;
export type Shape = z.infer<typeof ShapeSchema>;
export type Position = z.infer<typeof PositionSchema>;
export type LayerParams = z.infer<typeof LayerParamsSchema>;
export type Node = z.infer<typeof NodeSchema>;
export type Edge = z.infer<typeof EdgeSchema>;
export type GraphMetadata = z.infer<typeof GraphMetadataSchema>;
export type NetworkGraph = z.infer<typeof NetworkGraphSchema>;

// ----- Helpers ---------------------------------------------------------------

/**
 * Format a Zod error into a single human-readable string. Used to throw a
 * clean Error from `parseNetworkGraph` while preserving issue paths.
 */
function formatZodError(error: z.ZodError): string {
  const issues = error.issues
    .map((issue) => {
      const path = issue.path.length > 0 ? issue.path.join(".") : "(root)";
      return `  - ${path}: ${issue.message}`;
    })
    .join("\n");
  return `NetworkGraph validation failed:\n${issues}`;
}

/**
 * Parse-and-throw helper. Returns a typed NetworkGraph on success or throws
 * an Error with a readable summary of every validation issue.
 */
export function parseNetworkGraph(input: unknown): NetworkGraph {
  const result = NetworkGraphSchema.safeParse(input);
  if (!result.success) {
    throw new Error(formatZodError(result.error));
  }
  return result.data;
}

export interface SafeParseResult {
  ok: boolean;
  data?: NetworkGraph;
  error?: string;
}

/** Non-throwing variant suitable for UI flows that need to display errors. */
export function safeParseNetworkGraph(input: unknown): SafeParseResult {
  const result = NetworkGraphSchema.safeParse(input);
  if (result.success) {
    return { ok: true, data: result.data };
  }
  return { ok: false, error: formatZodError(result.error) };
}
