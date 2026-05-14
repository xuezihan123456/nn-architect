/**
 * Barrel re-export for the canonical NetworkGraph IR module.
 *
 * Import from `src/ir` rather than reaching into `src/ir/schema.ts` directly
 * so the public surface stays narrow and stable.
 */
export {
  LayerTypeSchema,
  ShapeSchema,
  PositionSchema,
  LayerParamsSchema,
  NodeSchema,
  EdgeSchema,
  GraphMetadataSchema,
  NetworkGraphSchema,
  parseNetworkGraph,
  safeParseNetworkGraph,
} from "./schema";

export type {
  LayerType,
  Shape,
  Position,
  LayerParams,
  Node,
  Edge,
  GraphMetadata,
  NetworkGraph,
  SafeParseResult,
} from "./schema";
