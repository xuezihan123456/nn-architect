import type { NetworkGraph, NetworkNode, NetworkEdge, Shape } from "../types";

const STORAGE_KEY = "nn-architect-network";

/** 可序列化的网络状态 */
interface SerializedNetwork {
  version: 1;
  inputShape: Shape;
  nodes: NetworkNode[];
  edges: NetworkEdge[];
}

/** 保存到 localStorage */
export function saveToLocalStorage(graph: NetworkGraph): void {
  const data: SerializedNetwork = {
    version: 1,
    inputShape: graph.inputShape,
    nodes: graph.nodes,
    edges: graph.edges,
  };
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(data));
  } catch {
    console.warn("Failed to save network to localStorage");
  }
}

/** 从 localStorage 加载 */
export function loadFromLocalStorage(): NetworkGraph | null {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const data: SerializedNetwork = JSON.parse(raw);
    if (data.version !== 1) return null;
    if (!Array.isArray(data.nodes) || !Array.isArray(data.inputShape)) return null;
    return {
      nodes: data.nodes,
      edges: data.edges ?? [],
      inputShape: data.inputShape,
    };
  } catch {
    return null;
  }
}

/** 导出为 JSON 字符串 */
export function exportToJSON(graph: NetworkGraph): string {
  const data: SerializedNetwork = {
    version: 1,
    inputShape: graph.inputShape,
    nodes: graph.nodes,
    edges: graph.edges,
  };
  return JSON.stringify(data, null, 2);
}

/** 从 JSON 字符串导入 */
export function importFromJSON(json: string): NetworkGraph | null {
  try {
    const data: SerializedNetwork = JSON.parse(json);
    if (data.version !== 1) return null;
    if (!Array.isArray(data.nodes) || !Array.isArray(data.inputShape)) return null;
    return {
      nodes: data.nodes,
      edges: data.edges ?? [],
      inputShape: data.inputShape,
    };
  } catch {
    return null;
  }
}

/** 触发文件下载 */
export function downloadJSON(graph: NetworkGraph, filename = "network.json"): void {
  const json = exportToJSON(graph);
  const blob = new Blob([json], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

/** 通过文件选择器上传并解析 JSON */
export function uploadJSON(): Promise<NetworkGraph | null> {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = ".json";
    input.onchange = () => {
      const file = input.files?.[0];
      if (!file) {
        resolve(null);
        return;
      }
      const reader = new FileReader();
      reader.onload = () => {
        const result = importFromJSON(reader.result as string);
        resolve(result);
      };
      reader.onerror = () => resolve(null);
      reader.readAsText(file);
    };
    input.click();
  });
}
