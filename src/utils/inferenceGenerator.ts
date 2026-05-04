import type { NetworkGraph } from "../types";

/**
 * 生成完整的推理/部署脚本
 */
export function generateInferenceScript(network: NetworkGraph): string {
  const { inputShape } = network;
  const batchSize = inputShape[0] ?? 1;
  const channels = inputShape.length >= 4 ? inputShape[1] : 3;
  const height = inputShape.length >= 4 ? inputShape[2] : 224;
  const width = inputShape.length >= 4 ? inputShape[3] : 224;

  return `#!/usr/bin/env python3
"""
NN-Architect 推理脚本
用法: python inference.py --image <path> [--weights <path>] [--onnx]
"""

import argparse
import time
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def preprocess(image_path: str, size: int = ${height}) -> torch.Tensor:
    img = Image.open(image_path).convert("RGB")
    img = img.resize((size, size), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    for c in range(3):
        arr[:, :, c] = (arr[:, :, c] - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor

def run_inference(model: torch.nn.Module, image_path: str, device: str = "cpu"):
    model.eval()
    model.to(device)
    x = preprocess(image_path).to(device)
    with torch.no_grad():
        start = time.perf_counter()
        logits = model(x)
        elapsed = time.perf_counter() - start
    probs = F.softmax(logits, dim=-1)
    top5_probs, top5_idx = probs.topk(5)
    print(f"推理耗时: {elapsed * 1000:.1f} ms")
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {logits.shape}")
    print("Top-5 预测:")
    for i in range(5):
        print(f"  #{i + 1}: class={top5_idx[0, i].item()}, prob={top5_probs[0, i].item():.4f}")
    return logits

def export_onnx(model: torch.nn.Module, output_path: str = "model.onnx"):
    model.eval()
    dummy = torch.randn(${batchSize}, ${channels}, ${height}, ${width})
    torch.onnx.export(
        model, dummy, output_path,
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=17,
    )
    print(f"ONNX 模型已导出: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="NN-Architect 推理工具")
    parser.add_argument("--image", type=str, help="输入图像路径")
    parser.add_argument("--weights", type=str, default=None, help="模型权重路径")
    parser.add_argument("--onnx", action="store_true", help="导出 ONNX 格式")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "mps"])
    args = parser.parse_args()

    from model import GeneratedNetwork
    model = GeneratedNetwork()
    if args.weights:
        state = torch.load(args.weights, map_location=args.device)
        model.load_state_dict(state)
        print(f"已加载权重: {args.weights}")
    if args.onnx:
        export_onnx(model)
        return
    if args.image:
        run_inference(model, args.image, args.device)
    else:
        dummy = torch.randn(${batchSize}, ${channels}, ${height}, ${width})
        out = model(dummy)
        print(f"Shape 验证: {dummy.shape} -> {out.shape}")

if __name__ == "__main__":
    main()
`;
}
