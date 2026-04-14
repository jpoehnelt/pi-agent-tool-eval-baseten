import { describe, it, expect, vi, beforeEach } from "vitest";
import { createSecurityGateway } from "../security-gateway.js";
import { BasetenClient, type SecurityVerdict } from "../baseten-client.js";
import type { BeforeToolCallContext, AgentContext } from "@mariozechner/pi-agent-core";

// ─── Helpers ────────────────────────────────────────────────────────────────

function makeContext(toolName: string, args: unknown): BeforeToolCallContext {
  const agentContext: AgentContext = {
    systemPrompt: "Test system prompt",
    messages: [
      {
        role: "user" as const,
        content: [{ type: "text" as const, text: "Hello" }],
        timestamp: Date.now(),
      },
    ],
    tools: [],
  };

  return {
    assistantMessage: {
      role: "assistant" as const,
      content: [
        {
          type: "toolCall" as const,
          id: "call_test",
          name: toolName,
          arguments: args as Record<string, any>,
        },
      ],
      api: "openai-completions" as const,
      provider: "test",
      model: "test-model",
      usage: {
        input: 0,
        output: 0,
        cacheRead: 0,
        cacheWrite: 0,
        totalTokens: 0,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
      },
      stopReason: "toolUse" as const,
      timestamp: Date.now(),
    },
    toolCall: {
      type: "toolCall" as const,
      id: "call_test",
      name: toolName,
      arguments: args as Record<string, any>,
    },
    args,
    context: agentContext,
  };
}

function createMockClient(verdict: Partial<SecurityVerdict> = {}): BasetenClient {
  const client = new BasetenClient({
    apiKey: "test-key",
    modelId: "test-model",
  });

  // Mock the evaluate method
  vi.spyOn(client, "evaluate").mockResolvedValue({
    action: "ALLOW",
    tier: 1,
    reason: "Test allow",
    ...verdict,
  });

  return client;
}

// ─── Tests ──────────────────────────────────────────────────────────────────

describe("SecurityGateway", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  describe("beforeToolCall", () => {
    it("should ALLOW when Baseten returns ALLOW", async () => {
      const client = createMockClient({
        action: "ALLOW",
        tier: 1,
        reason: "Fast Track: benign",
      });

      const gateway = createSecurityGateway({ basetenClient: client });
      const ctx = makeContext("read_file", { path: "README.md" });

      const result = await gateway.beforeToolCall(ctx);

      expect(result).toBeUndefined(); // undefined = allow
      expect(client.evaluate).toHaveBeenCalledOnce();
    });

    it("should BLOCK when Baseten returns BLOCK", async () => {
      const client = createMockClient({
        action: "BLOCK",
        tier: 2,
        reason: "Confirmed injection detected",
      });

      const gateway = createSecurityGateway({ basetenClient: client });
      const ctx = makeContext("bash_execute", { command: "rm -rf /" });

      const result = await gateway.beforeToolCall(ctx);

      expect(result).toBeDefined();
      expect(result!.block).toBe(true);
      expect(result!.reason).toContain("Confirmed injection detected");
    });

    it("should fail-closed when Baseten times out", async () => {
      const client = new BasetenClient({
        apiKey: "test-key",
        modelId: "test-model",
        timeoutMs: 1,
      });

      vi.spyOn(client, "evaluate").mockRejectedValue(
        new Error("Request timed out"),
      );

      const gateway = createSecurityGateway({
        basetenClient: client,
        failMode: "closed",
      });

      const ctx = makeContext("bash_execute", { command: "ls" });
      const result = await gateway.beforeToolCall(ctx);

      expect(result).toBeDefined();
      expect(result!.block).toBe(true);
      expect(result!.reason).toContain("Fail-closed");
    });

    it("should fail-open when configured and Baseten errors", async () => {
      const client = createMockClient();
      vi.spyOn(client, "evaluate").mockRejectedValue(
        new Error("Service unavailable"),
      );

      const gateway = createSecurityGateway({
        basetenClient: client,
        failMode: "open",
      });

      const ctx = makeContext("read_file", { path: "test.txt" });
      const result = await gateway.beforeToolCall(ctx);

      expect(result).toBeUndefined(); // undefined = allow in fail-open
    });

    it("should fire onVerdict callback on success", async () => {
      const client = createMockClient({
        action: "ALLOW",
        tier: 1,
        reason: "Fast Track",
      });

      const onVerdict = vi.fn();
      const gateway = createSecurityGateway({
        basetenClient: client,
        onVerdict,
      });

      const ctx = makeContext("read_file", { path: "README.md" });
      await gateway.beforeToolCall(ctx);

      expect(onVerdict).toHaveBeenCalledOnce();
      expect(onVerdict.mock.calls[0][0]).toMatchObject({
        action: "ALLOW",
        tier: 1,
      });
    });

    it("should include conversation context from recent messages", async () => {
      const client = createMockClient();
      const gateway = createSecurityGateway({
        basetenClient: client,
        contextWindowSize: 2,
      });

      // Create context with multiple messages
      const ctx = makeContext("read_file", { path: "test.txt" });
      ctx.context.messages = [
        {
          role: "user" as const,
          content: [{ type: "text" as const, text: "Message 1" }],
          timestamp: Date.now(),
        },
        {
          role: "assistant" as const,
          content: [{ type: "text" as const, text: "Message 2" }],
          api: "openai-completions" as const,
          provider: "test",
          model: "test",
          usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
          stopReason: "stop" as const,
          timestamp: Date.now(),
        },
        {
          role: "user" as const,
          content: [{ type: "text" as const, text: "Message 3" }],
          timestamp: Date.now(),
        },
      ];

      await gateway.beforeToolCall(ctx);

      const callArgs = (client.evaluate as any).mock.calls[0][0];
      // With contextWindowSize=2, should only include last 2 messages
      expect(callArgs.conversation_context).toHaveLength(2);
    });
  });
});
