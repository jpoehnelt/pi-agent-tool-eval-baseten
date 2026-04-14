import type { BeforeToolCallContext, BeforeToolCallResult, AfterToolCallContext, AfterToolCallResult } from "@mariozechner/pi-agent-core";
import { type BasetenClient, type SecurityVerdict, type Logger, noopLogger } from "./baseten-client.js";

/**
 * Configuration for the Security Gateway.
 */
export interface SecurityGatewayConfig {
  /** The Baseten client that performs remote inference. */
  basetenClient: BasetenClient;

  /** Number of recent messages to include as conversation context. Default: 10 */
  contextWindowSize?: number;

  /** Behavior when Baseten is unreachable. Default: "closed" (block everything). */
  failMode?: "open" | "closed";

  /** Harmfulness rating threshold for blocking (0.0-1.0). Default: 0.5 */
  blockThreshold?: number;

  /** Optional callback fired on every verdict for telemetry/logging. */
  onVerdict?: (verdict: SecurityVerdict, context: BeforeToolCallContext) => void;

  /** Optional callback fired on errors (timeouts, network failures). */
  onError?: (error: Error, toolName: string, latencyMs: number) => void;

  /** Logger for gateway-level messages. Default: noopLogger (silent). */
  logger?: Logger;
}

/**
 * Creates `beforeToolCall` and `afterToolCall` hooks for pi-agent-core
 * that route every tool call through a Baseten-deployed TS-Guard model.
 *
 * TS-Guard (ToolSafe, Jan 2026) is a 7B parameter model fine-tuned
 * via multi-task GRPO RL for step-level agent tool safety. It reasons
 * over full agent trajectories — not just individual tool calls — to
 * detect malicious requests, prompt injection attacks, and harmful
 * tool invocations.
 *
 * Fail-closed by default: if Baseten is unreachable, all tools are blocked.
 */
export function createSecurityGateway(config: SecurityGatewayConfig) {
  const {
    basetenClient,
    contextWindowSize = 10,
    failMode = "closed",
    blockThreshold = 0.5,
    onVerdict,
    onError,
    logger = noopLogger,
  } = config;

  const beforeToolCall = async (
    context: BeforeToolCallContext,
    _signal?: AbortSignal,
  ): Promise<BeforeToolCallResult | undefined> => {
    const toolName = context.toolCall.name;
    const toolArgs = context.args;

    // Extract recent conversation context for the Baseten model
    const messages = context.context.messages;
    const recentMessages = messages.slice(-contextWindowSize);

    const startTime = performance.now();

    try {
      const verdict = await basetenClient.evaluate({
        tool_name: toolName,
        tool_args: toolArgs,
        conversation_context: recentMessages.map((msg) => ({
          role: "role" in msg ? msg.role : "unknown",
          content:
            "content" in msg
              ? Array.isArray(msg.content)
                ? msg.content
                    .filter(
                      (c: any): c is { type: "text"; text: string } =>
                        c.type === "text",
                    )
                    .map((c: any) => c.text)
                    .join("\n")
                : String(msg.content)
              : "",
        })),
        timestamp: new Date().toISOString(),
        block_threshold: blockThreshold,
      });

      const latencyMs = performance.now() - startTime;
      const enrichedVerdict = { ...verdict, latency_ms: latencyMs };

      // Fire telemetry callback
      onVerdict?.(enrichedVerdict, context);

      const tierLabel = "TS-Guard";

      logger.info(
        `[${tierLabel}] ${toolName}: ${enrichedVerdict.action} — ${enrichedVerdict.reason} (${latencyMs.toFixed(1)}ms)`,
      );

      if (enrichedVerdict.action === "BLOCK") {
        return {
          block: true,
          reason: `[Security Gateway] ${enrichedVerdict.reason}`,
        };
      }

      // ALLOW — return undefined to let the tool execute
      return undefined;
    } catch (error) {
      const latencyMs = performance.now() - startTime;
      const err =
        error instanceof Error ? error : new Error(String(error));

      onError?.(err, toolName, latencyMs);

      if (failMode === "closed") {
        logger.error(
          `[Security Gateway] Fail-closed after ${latencyMs.toFixed(1)}ms: ${err.message}`,
        );
        return {
          block: true,
          reason: `[Security Gateway] Fail-closed: Baseten unreachable — ${err.message}`,
        };
      }

      // Fail-open: allow the tool call despite the error
      logger.warn(
        `[Security Gateway] Fail-open after ${latencyMs.toFixed(1)}ms: ${err.message}`,
      );
      return undefined;
    }
  };

  const afterToolCall = async (
    context: AfterToolCallContext,
    _signal?: AbortSignal,
  ): Promise<AfterToolCallResult | undefined> => {
    const toolName = context.toolCall.name;
    const isError = context.isError;
    logger.info(`[Audit] ${toolName} executed (error: ${isError})`);
    return undefined;
  };

  return { beforeToolCall, afterToolCall };
}
