import { preprocessImage } from "./preprocess";

interface ImageUploaderProps {
  inputShape: number[];
  onTensorReady: (tensor: Float32Array, fileName: string) => void;
  onError?: (message: string) => void;
}

export function ImageUploader({ inputShape, onTensorReady, onError }: ImageUploaderProps) {
  return (
    <label
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: 8,
        border: "1px solid rgba(90, 246, 255, 0.25)",
        borderRadius: 6,
        color: "#d6f6ff",
        cursor: "pointer",
        padding: "8px 10px",
      }}
    >
      Upload image
      <input
        type="file"
        accept="image/png,image/jpeg,image/webp"
        style={{ display: "none" }}
        onChange={async (event) => {
          const file = event.target.files?.[0];
          if (!file) return;
          try {
            const tensor = await preprocessImage(file, inputShape);
            onTensorReady(tensor, file.name);
          } catch (error) {
            onError?.(error instanceof Error ? error.message : "Image preprocessing failed");
          }
        }}
      />
    </label>
  );
}
