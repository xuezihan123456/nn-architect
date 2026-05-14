import type { MigrationPlan } from "./types";

/**
 * Generate a Python migration script. The script:
 *   1. Loads the old checkpoint via torch.load.
 *   2. Builds a state_dict mask of surviving tensors (full + partial slicing).
 *   3. Saves the masked state_dict to the new checkpoint path.
 *   4. Emits peft-style LoRA annotations describing where to attach adapters.
 *
 * The output is a self-contained text blob; nothing is executed here.
 */
export function generateMigrationScript(
  plan: MigrationPlan,
  fromCheckpoint: string,
  toCheckpoint: string
): string {
  const fullIds = plan.survivals
    .filter((s) => s.survives === "full")
    .map((s) => s.nodeId);
  const partial = plan.survivals.filter((s) => s.survives === "partial");
  const retrain = plan.mustRetrain;

  const fullArr = pyList(fullIds);
  const partialEntries = partial
    .map(
      (s) =>
        `    {"nodeId": "${s.nodeId}", "shape_before": ${pyList(s.shapeBefore ?? [])}, "shape_after": ${pyList(s.shapeAfter ?? [])}},`
    )
    .join("\n");
  const loraEntries = plan.lora
    .map(
      (l) =>
        `    {"between": ("${l.betweenNodes[0]}", "${l.betweenNodes[1]}"), "rank": ${l.rank}},  # ${escape(l.reason)}`
    )
    .join("\n");

  return `"""
Auto-generated weight migration script.
Plan: ${plan.summary}
From: ${fromCheckpoint}
To:   ${toCheckpoint}
"""
import torch
from collections import OrderedDict

# Nodes whose pretrained tensors copy over byte-for-byte.
FULL_SURVIVORS = ${fullArr}

# Nodes whose tensors carry over with shape adaptation (truncate or zero-pad).
PARTIAL_SURVIVORS = [
${partialEntries}
]

# Nodes that must be re-trained from scratch.
MUST_RETRAIN = ${pyList(retrain)}

# peft-style LoRA stitches to insert.
LORA_STITCHES = [
${loraEntries}
]


def migrate_state_dict(src_path: str, dst_path: str) -> "OrderedDict[str, torch.Tensor]":
    """Filter and reshape the source state_dict into a new checkpoint."""
    src = torch.load(src_path, map_location="cpu")
    new_state_dict: "OrderedDict[str, torch.Tensor]" = OrderedDict()

    keep_ids = set(FULL_SURVIVORS)
    partial_map = {entry["nodeId"]: entry for entry in PARTIAL_SURVIVORS}

    for key, tensor in src.items():
        node_id = key.split(".")[0]
        if node_id in keep_ids:
            new_state_dict[key] = tensor
        elif node_id in partial_map:
            target_shape = partial_map[node_id]["shape_after"]
            new_state_dict[key] = _adapt_tensor(tensor, target_shape)
        # else: drop (removed layer or shape-incompatible mod)

    torch.save(new_state_dict, dst_path)
    return new_state_dict


def _adapt_tensor(tensor: torch.Tensor, target_shape):
    """Truncate or zero-pad a tensor to fit the new shape."""
    if list(tensor.shape) == list(target_shape):
        return tensor
    out = torch.zeros(target_shape, dtype=tensor.dtype)
    slices = tuple(slice(0, min(a, b)) for a, b in zip(tensor.shape, target_shape))
    out[slices] = tensor[slices]
    return out


def attach_lora_adapters(model):
    """Annotation hook: wire up peft.LoraConfig per stitch above.

    from peft import LoraConfig, get_peft_model
    """
    for stitch in LORA_STITCHES:
        upstream_id, _ = stitch["between"]
        print(f"# attach LoRA r={stitch['rank']} to module {upstream_id}")
    return model


if __name__ == "__main__":
    migrate_state_dict("${fromCheckpoint}", "${toCheckpoint}")
`;
}

function pyList(values: (string | number)[]): string {
  if (values.length === 0) return "[]";
  const parts = values.map((v) =>
    typeof v === "number" ? String(v) : `"${escape(String(v))}"`
  );
  return `[${parts.join(", ")}]`;
}

function escape(text: string): string {
  return text.replace(/\\/g, "\\\\").replace(/"/g, '\\"');
}
