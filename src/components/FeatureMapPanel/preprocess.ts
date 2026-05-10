export async function preprocessImage(
  file: File,
  targetShape: number[]
): Promise<Float32Array> {
  if (targetShape.length !== 4) {
    throw new Error(`Expected input shape [B, C, H, W], received [${targetShape.join(", ")}]`);
  }
  if (typeof document === "undefined" || typeof URL === "undefined") {
    throw new Error("Image preprocessing requires a browser DOM");
  }

  const [, channels, height, width] = targetShape;
  const image = new Image();
  const url = URL.createObjectURL(file);

  try {
    await new Promise<void>((resolve, reject) => {
      image.onload = () => resolve();
      image.onerror = () => reject(new Error("Could not load image"));
      image.src = url;
    });

    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    if (!context) throw new Error("Canvas 2D is unavailable");
    context.drawImage(image, 0, 0, width, height);
    const pixels = context.getImageData(0, 0, width, height);

    const means = [0.485, 0.456, 0.406];
    const stds = [0.229, 0.224, 0.225];
    const data = new Float32Array(channels * height * width);

    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const pixelIndex = (y * width + x) * 4;
        for (let channel = 0; channel < channels; channel += 1) {
          const source = pixels.data[pixelIndex + Math.min(channel, 2)] / 255;
          data[channel * height * width + y * width + x] =
            (source - (means[channel] ?? 0.5)) / (stds[channel] ?? 0.5);
        }
      }
    }

    return data;
  } finally {
    URL.revokeObjectURL(url);
  }
}
