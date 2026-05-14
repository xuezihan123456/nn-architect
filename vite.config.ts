import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import electron from "vite-plugin-electron";
import renderer from "vite-plugin-electron-renderer";
import path from "node:path";

// https://vite.dev/config/
export default defineConfig({
  plugins: [
    react(),
    electron([
      {
        entry: "electron/main.ts",
        vite: {
          build: {
            outDir: "dist-electron",
            rollupOptions: {
              external: ["electron"],
            },
          },
        },
      },
      {
        entry: "electron/preload.ts",
        onstart(args) {
          args.reload();
        },
        vite: {
          build: {
            outDir: "dist-electron",
            rollupOptions: {
              external: ["electron"],
            },
          },
        },
      },
    ]),
    renderer(),
  ],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
  build: {
    rollupOptions: {
      output: {
        // Manual chunk grouping for heavy v2 modules to keep main bundle small.
        // Function form is used so the build does not crash when an optional
        // dependency (three, onnxruntime-web, etc.) is not yet installed.
        manualChunks(id: string) {
          if (!id) return undefined;
          const normalized = id.replace(/\\/g, "/");

          // 3D rendering stack: three.js + react-three-fiber + drei
          if (
            normalized.includes("/node_modules/three/") ||
            normalized.includes("/node_modules/@react-three/fiber/") ||
            normalized.includes("/node_modules/@react-three/drei/")
          ) {
            return "three";
          }

          // ONNX runtime web (WASM + WebGPU backends are heavy)
          if (normalized.includes("/node_modules/onnxruntime-web/")) {
            return "onnx";
          }

          // Project-local parsers (PyTorch, HF Hub, tree-sitter wrappers, ...)
          if (normalized.includes("/src/parsers/")) {
            return "parsers";
          }

          // Project-local intelligence layer (LLM architect, retry loop, ...)
          if (normalized.includes("/src/intelligence/")) {
            return "intelligence";
          }

          return undefined;
        },
      },
    },
  },
});
