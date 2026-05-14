export type TensorLOD = "full" | "simplified" | "billboard";

export interface LODInput {
  totalNodes: number;
  cameraDistance: number;
}

export function getLODForNode(input: LODInput): TensorLOD {
  const { totalNodes, cameraDistance } = input;

  if (totalNodes < 30) return "full";
  if (cameraDistance < 20) return "full";
  if (cameraDistance < 60) return "simplified";
  return "billboard";
}
