import { useEffect, useRef } from "react";
import { attentionToHeatmapData } from "./tensorToCanvas";
import type { ColorMapName } from "./ColorMaps";

interface AttentionHeatmapProps {
  attention: Float32Array;
  shape: number[];
  colormap?: ColorMapName;
}

export function AttentionHeatmap({
  attention,
  shape,
  colormap = "viridis",
}: AttentionHeatmapProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const heatmap = attentionToHeatmapData(attention, shape, colormap);
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) return;
    canvas.width = heatmap.width;
    canvas.height = heatmap.height;
    const image = context.createImageData(heatmap.width, heatmap.height);
    image.data.set(heatmap.data);
    context.putImageData(image, 0, 0);
  }, [attention, colormap, shape]);

  return (
    <canvas
      ref={canvasRef}
      aria-label="Attention heatmap"
      style={{ width: "100%", maxWidth: 260, imageRendering: "pixelated" }}
    />
  );
}
