/**
 * Weight-aware surgery types.
 *
 * When a user mutates a graph that has imported pretrained weights, we need to
 * tell them exactly which weights survive the edit, which need re-training,
 * and where LoRA stitching is feasible.
 */

/** Per-node survival classification after a graph edit. */
export interface WeightSurvival {
  /** Node id (typically the id from the *new* graph; for removed nodes, the old id). */
  nodeId: string;
  /** Layer type (e.g. "Conv2d", "Linear"). */
  layerType: string;
  /**
   * - `full`    : weights carry over byte-for-byte.
   * - `partial` : same layer type but shape changed; can truncate / pad / re-init slice.
   * - `none`    : weight cannot be reused (inserted node or layer-type changed).
   */
  survives: "full" | "partial" | "none";
  /** Human-readable explanation for the migration report. */
  reason: string;
  /** Original weight tensor shape (best-effort flat numeric array). */
  shapeBefore?: number[];
  /** New weight tensor shape (best-effort flat numeric array). */
  shapeAfter?: number[];
}

/** A LoRA stitch suggestion bridging a small insertion between two larger frozen layers. */
export interface LoRAStitch {
  /** [upstreamNodeId, downstreamNodeId] in the new graph. */
  betweenNodes: [string, string];
  /** Suggested LoRA rank. */
  rank: number;
  /** Why this stitch is worth doing. */
  reason: string;
}

/** Full migration plan emitted by the analyzer. */
export interface MigrationPlan {
  survivals: WeightSurvival[];
  lora: LoRAStitch[];
  /** Node ids that introduce fresh parameters with no carryover. */
  mustRetrain: string[];
  /** Soft warnings (e.g. removed layers losing weights). */
  warnings: string[];
  /** Sum of parameters across `mustRetrain` nodes + LoRA adapters. */
  estimatedTrainableParams: number;
  /** One-line plain-language summary. */
  summary: string;
}
