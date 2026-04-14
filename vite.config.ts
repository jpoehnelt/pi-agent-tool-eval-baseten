import { defineConfig } from "vite-plus";

export default defineConfig({
  test: {
    include: ["src/**/*.test.ts"],
  },

  lint: {
    ignorePatterns: ["dist/**", "node_modules/**", "baseten-model/**"],
  },

  fmt: {
    semi: true,
    singleQuote: false,
  },

  build: {
    lib: {
      entry: "src/index.ts",
      formats: ["es"],
    },
    rollupOptions: {
      external: [
        "@mariozechner/pi-agent-core",
        "@mariozechner/pi-ai",
        "@sinclair/typebox",
        "dotenv",
      ],
    },
  },
});
