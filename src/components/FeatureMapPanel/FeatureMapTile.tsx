import { useEffect, useRef } from "react";
import type { ImageDataLike } from "./tensorToCanvas";

interface FeatureMapTileProps {
  title: string;
  image: ImageDataLike;
  onClick?: () => void;
}

export function FeatureMapTile({ title, image, onClick }: FeatureMapTileProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) return;
    canvas.width = image.width;
    canvas.height = image.height;
    const canvasImage = context.createImageData(image.width, image.height);
    canvasImage.data.set(image.data);
    context.putImageData(canvasImage, 0, 0);
  }, [image]);

  return (
    <button
      type="button"
      onClick={onClick}
      title={title}
      style={{
        width: 58,
        height: 70,
        border: "1px solid rgba(90, 246, 255, 0.2)",
        borderRadius: 6,
        background: "rgba(8, 14, 26, 0.92)",
        color: "#9fb6d0",
        padding: 4,
      }}
    >
      <canvas ref={canvasRef} style={{ width: 48, height: 48, imageRendering: "pixelated" }} />
      <span style={{ display: "block", fontSize: 10 }}>{title}</span>
    </button>
  );
}
