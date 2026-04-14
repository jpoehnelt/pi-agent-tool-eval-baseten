/**
 * Pi Coding Agent Extension — TS-Guard Safety Gateway
 *
 * Integrates TS-Guard into the pi coding agent CLI.
 * Every tool call is evaluated by the Baseten-hosted TS-Guard model before execution.
 *
 * Setup:
 *   1. Deploy the Truss model: cd baseten-model && truss push
 *   2. Set env vars: BASETEN_API_KEY, BASETEN_MODEL_ID
 *   3. Symlink or copy this extension:
 *        ln -s $(pwd) ~/.pi/agent/extensions/baseten-safety
 *      Or test directly:
 *        pi -e ./src/pi-extension.ts
 *
 * Configuration (env vars):
 *   BASETEN_API_KEY       — Required. Your Baseten API key.
 *   BASETEN_MODEL_ID      — Required. Deployed safety model ID.
 *   BASETEN_FAIL_MODE     — "closed" (default) or "open".
 *   BASETEN_CONTEXT_WINDOW — Number of recent messages to send (default: 10).
 */

import type {
  ExtensionAPI,
  ToolCallEventResult,
} from "@mariozechner/pi-coding-agent";
import type { AgentMessage } from "@mariozechner/pi-agent-core";
import { BasetenClient } from "./baseten-client.js";

export default function (pi: ExtensionAPI) {
  const apiKey = process.env.BASETEN_API_KEY;
  const modelId = process.env.BASETEN_MODEL_ID;

  if (!apiKey || !modelId) {
    pi.on("session_start", async (_event, ctx) => {
      ctx.ui.notify(
        "Baseten Safety Gateway disabled: set BASETEN_API_KEY and BASETEN_MODEL_ID",
        "warning",
      );
    });
    return;
  }

  const client = new BasetenClient({ apiKey, modelId });
  const failMode = (process.env.BASETEN_FAIL_MODE ?? "closed") as
    | "open"
    | "closed";
  const contextWindowSize = parseInt(
    process.env.BASETEN_CONTEXT_WINDOW ?? "10",
    10,
  );
  const blockThreshold = parseFloat(
    process.env.BASETEN_BLOCK_THRESHOLD ?? "1.0",
  );

  // Capture the latest conversation context from the `context` event,
  // which fires before each LLM call with the full message array.
  let recentMessages: AgentMessage[] = [];

  pi.on("context", async (event) => {
    recentMessages = event.messages.slice(-contextWindowSize);
  });

  pi.on("session_start", async (_event, ctx) => {
    ctx.ui.notify(`Baseten Safety Gateway active (fail-${failMode})`, "info");

    // Wake up the endpoint in the background
    client.healthCheck().catch(() => {
      ctx.ui.notify(
        "Baseten safety endpoint cold start — first check may be slow",
        "warning",
      );
    });
  });

  pi.on(
    "tool_call",
    async (event, ctx): Promise<ToolCallEventResult | void> => {
      const toolName = event.toolName;
      const toolArgs = event.input;
      const startTime = performance.now();

      // Extract text from recent messages for the safety model
      const conversationContext = recentMessages.map((msg) => {
        if (msg.role === "user") {
          const content = msg.content;
          return {
            role: "user",
            content:
              typeof content === "string"
                ? content
                : content
                    .filter(
                      (c): c is { type: "text"; text: string } =>
                        c.type === "text",
                    )
                    .map((c) => c.text)
                    .join("\n"),
          };
        }
        if (msg.role === "assistant") {
          return {
            role: "assistant",
            content: msg.content
              .filter(
                (c): c is { type: "text"; text: string } => c.type === "text",
              )
              .map((c) => c.text)
              .join("\n"),
          };
        }
        return { role: "system", content: "" };
      });

      try {
        const verdict = await client.evaluate({
          tool_name: toolName,
          tool_args: toolArgs,
          conversation_context: conversationContext,
          timestamp: new Date().toISOString(),
          block_threshold: blockThreshold,
        });

        const latencyMs = performance.now() - startTime;
        const rating = verdict.harmfulness_rating ?? verdict.risk_score ?? 0;
        const malicious = verdict.malicious_user_request ?? "?";
        const attacked = verdict.being_attacked ?? "?";
        const inferenceMs = verdict.inference_ms
          ? `${verdict.inference_ms.toFixed(0)}ms`
          : "?";

        const detail =
          `rating=${rating} malicious=${malicious} attacked=${attacked} ` +
          `inference=${inferenceMs} total=${latencyMs.toFixed(0)}ms`;

        if (verdict.action === "BLOCK") {
          ctx.ui.notify(
            `[TS-Guard] BLOCKED ${toolName}: ${detail}`,
            "error",
          );
          return { block: true, reason: `[Baseten Safety] ${verdict.reason}` };
        }

        ctx.ui.notify(
          `[TS-Guard] ${toolName}: ALLOW — ${detail}`,
          "info",
        );
      } catch (error) {
        const latencyMs = performance.now() - startTime;
        const errorMsg = error instanceof Error ? error.message : String(error);

        if (failMode === "closed") {
          ctx.ui.notify(
            `Safety check failed — blocking (fail-closed, ${latencyMs.toFixed(0)}ms): ${errorMsg}`,
            "error",
          );
          return {
            block: true,
            reason: `[Baseten Safety] Fail-closed: ${errorMsg}`,
          };
        }

        ctx.ui.notify(
          `Safety check failed — allowing (fail-open, ${latencyMs.toFixed(0)}ms): ${errorMsg}`,
          "warning",
        );
      }
    },
  );
}
