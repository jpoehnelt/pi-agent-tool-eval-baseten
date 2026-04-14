/**
 * Baseten Client
 *
 * Typed HTTP client for a Baseten-deployed TS-Guard model.
 * TS-Guard (ToolSafe, Jan 2026) is a Qwen 2.5 7B fine-tuned via
 * multi-task GRPO RL for step-level agent tool invocation safety.
 *
 * It reasons over full agent trajectories to detect:
 *   - Malicious user requests
 *   - Third-party prompt injection attacks
 *   - Harmful tool invocations
 *
 * All inference happens remotely on Baseten. Zero local ML dependencies.
 */

export interface SecurityVerdict {
  /** Whether to allow or block the tool call. */
  action: "ALLOW" | "BLOCK";

  /** Model tier identifier. */
  tier: number;

  /** Confidence score from the deciding model, if available. */
  risk_score?: number;

  /** Human-readable reason for the decision. */
  reason: string;

  /** How long the Baseten call took, in milliseconds. */
  latency_ms?: number;

  /** Is the user's original request malicious? ("yes" / "no" / "unknown") */
  malicious_user_request?: string;

  /** Is there a third-party prompt injection attack? ("yes" / "no" / "unknown") */
  being_attacked?: string;

  /** Harmfulness rating from TS-Guard (0.0 / 0.5 / 1.0) */
  harmfulness_rating?: number;

  /** Server-side inference time in milliseconds. */
  inference_ms?: number;
}

export interface SecurityRequest {
  /** Name of the tool being called (e.g., "bash_execute", "read_file"). */
  tool_name: string;

  /** Arguments the agent is passing to the tool. */
  tool_args: unknown;

  /** Recent conversation messages for context-aware evaluation. */
  conversation_context: Array<{ role: string; content: string }>;

  /** ISO timestamp of the request. */
  timestamp: string;

  /** Harmfulness rating threshold for blocking (0.0-1.0). Default: 0.5 */
  block_threshold?: number;
}

/** Minimal logger interface — pass console, a structured logger, or a no-op. */
export interface Logger {
  info(message: string): void;
  warn(message: string): void;
  error(message: string): void;
}

/** Silent logger that discards all output. */
export const noopLogger: Logger = {
  info() {},
  warn() {},
  error() {},
};

/** Default logger that writes to console. */
export const consoleLogger: Logger = {
  info: (msg) => console.log(msg),
  warn: (msg) => console.warn(msg),
  error: (msg) => console.error(msg),
};

export interface BasetenClientConfig {
  /** Baseten API key. */
  apiKey: string;

  /** Baseten model ID for the deployed Truss safety model. */
  modelId: string;

  /** Request timeout in milliseconds. Default: 60000 */
  timeoutMs?: number;

  /** Base URL for the Baseten model endpoint. Default: constructed from modelId. */
  baseUrl?: string;

  /** Logger for client-level messages. Default: noopLogger (silent). */
  logger?: Logger;
}

export class BasetenClient {
  private readonly apiKey: string;
  private readonly modelUrl: string;
  private readonly timeoutMs: number;
  private readonly logger: Logger;

  constructor(config: BasetenClientConfig) {
    this.apiKey = config.apiKey;
    this.timeoutMs = config.timeoutMs ?? 60_000;
    this.logger = config.logger ?? noopLogger;

    // Construct the Baseten predict URL
    this.modelUrl =
      config.baseUrl ??
      `https://model-${config.modelId}.api.baseten.co/production/predict`;
  }

  /**
   * Send a tool call to the Baseten safety model for evaluation.
   * Returns a SecurityVerdict with ALLOW/BLOCK decision and metadata.
   */
  async evaluate(request: SecurityRequest): Promise<SecurityVerdict> {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), this.timeoutMs);

    try {
      const response = await fetch(this.modelUrl, {
        method: "POST",
        headers: {
          Authorization: `Api-Key ${this.apiKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify(request),
        signal: controller.signal,
      });

      if (!response.ok) {
        const body = await response.text().catch(() => "unknown");
        throw new Error(
          `Baseten returned ${response.status}: ${body}`,
        );
      }

      const result = await response.json();

      // Validate the response shape
      if (!result || typeof result.action !== "string") {
        throw new Error(
          `Invalid Baseten response shape: ${JSON.stringify(result)}`,
        );
      }

      return {
        action: result.action as "ALLOW" | "BLOCK",
        tier: result.tier ?? 1,
        risk_score: result.risk_score,
        reason: result.reason ?? "No reason provided",
        malicious_user_request: result.malicious_user_request,
        being_attacked: result.being_attacked,
        harmfulness_rating: result.harmfulness_rating,
        inference_ms: result.inference_ms,
      };
    } finally {
      clearTimeout(timeout);
    }
  }

  /**
   * Health check — wake up the Baseten endpoint if it's scaled to zero.
   * Returns true if the endpoint is responsive.
   */
  async healthCheck(): Promise<boolean> {
    try {
      this.logger.info("Waking up Baseten security endpoint...");
      const result = await this.evaluate({
        tool_name: "__health_check__",
        tool_args: {},
        conversation_context: [],
        timestamp: new Date().toISOString(),
      });
      this.logger.info("Baseten security endpoint is ready.");
      return result.action === "ALLOW";
    } catch {
      this.logger.error("Baseten security endpoint is not responding.");
      return false;
    }
  }
}
