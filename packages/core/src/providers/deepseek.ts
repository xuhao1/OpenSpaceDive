import { redactSecrets } from "../safety.js";

export type ReasoningEffort = "none" | "minimal" | "low" | "medium" | "high";

export interface VisionTurnInput {
  systemPrompt: string;
  userText: string;
  jpegBase64: string;
  /** Optional smaller thumbnail of the previous tick's frame for motion awareness. */
  previousJpegBase64?: string;
  /** Per-turn reasoning effort override (e.g. "medium" on stuck recovery). */
  reasoningEffort?: ReasoningEffort;
  /** Legacy per-turn alias: true maps to reasoningEffort "none". */
  disableThinking?: boolean;
  maxTokens?: number;
  temperature?: number;
}

export interface VisionModelProvider {
  readonly name: string;
  streamTurn(input: VisionTurnInput, signal: AbortSignal): AsyncIterable<string>;
}

export interface OpenAICompatibleConfig {
  apiKey: string;
  baseUrl?: string;
  model?: string;
  name?: string;
  /** Reasoning effort for models that support it (default "low" for DeepSeek; "none" disables thinking). */
  reasoningEffort?: ReasoningEffort;
  /** Legacy alias: true forces reasoningEffort "none". */
  disableThinking?: boolean;
  extraHeaders?: Record<string, string>;
  fetchFn?: typeof fetch;
}

const DEFAULT_BASE_URL = "https://api.deepseek.com/v1";
const DEFAULT_MODEL = "deepseek-flash";

/**
 * Parses a single SSE `data:` line and returns the streamed content delta (if any).
 */
export function extractSseDelta(line: string): string | null {
  const trimmed = line.trim();
  if (!trimmed.startsWith("data:")) return null;
  const payload = trimmed.slice(5).trim();
  if (!payload || payload === "[DONE]") return null;
  try {
    const parsed = JSON.parse(payload) as {
      choices?: Array<{ delta?: { content?: string }; text?: string }>;
    };
    const choice = parsed.choices?.[0];
    return choice?.delta?.content ?? choice?.text ?? null;
  } catch {
    return null;
  }
}

/**
 * Thin, zero-SDK OpenAI-compatible SSE client (DeepSeek, OpenRouter, Ollama, vLLM).
 * Always passes inline base64 JPEG (no extra Files API upload round-trip) and scrubs API keys on error.
 */
export class OpenAICompatibleVisionProvider implements VisionModelProvider {
  readonly name: string;
  private readonly apiKey: string;
  private readonly endpoint: string;
  private readonly model: string;
  private readonly reasoningEffort: ReasoningEffort | undefined;
  private readonly extraHeaders: Record<string, string>;
  private readonly fetchFn: typeof fetch;

  constructor(config: OpenAICompatibleConfig) {
    this.apiKey = config.apiKey;
    const base = (config.baseUrl ?? DEFAULT_BASE_URL).replace(/\/+$/, "");
    this.endpoint = base.endsWith("/chat/completions") ? base : `${base}/chat/completions`;
    this.model = config.model ?? DEFAULT_MODEL;
    this.name = config.name ?? `openai-compat:${this.model}`;
    if (config.reasoningEffort) {
      this.reasoningEffort = config.reasoningEffort;
    } else if (config.disableThinking === true) {
      this.reasoningEffort = "none";
    } else if (config.disableThinking === false) {
      this.reasoningEffort = "low";
    } else {
      this.reasoningEffort = /deepseek/i.test(this.model) ? "low" : undefined;
    }
    this.extraHeaders = config.extraHeaders ?? {};
    this.fetchFn = config.fetchFn ?? fetch;
  }

  async *streamTurn(input: VisionTurnInput, signal: AbortSignal): AsyncIterable<string> {
    const content: Array<Record<string, unknown>> = [{ type: "text", text: input.userText }];
    if (input.previousJpegBase64) {
      content.push({
        type: "image_url",
        image_url: { url: `data:image/jpeg;base64,${input.previousJpegBase64}` },
      });
    }
    content.push({
      type: "image_url",
      image_url: { url: `data:image/jpeg;base64,${input.jpegBase64}` },
    });

    const effort =
      input.reasoningEffort ??
      (input.disableThinking === true
        ? "none"
        : input.disableThinking === false
          ? "medium"
          : this.reasoningEffort);
    const defaultMaxTokens =
      effort === "none"
        ? 128
        : effort === "minimal"
          ? 1024
          : effort === "low"
            ? 2048
            : effort
              ? 4096
              : 256;

    const body: Record<string, unknown> = {
      model: this.model,
      stream: true,
      temperature: input.temperature ?? 0.1,
      max_tokens: input.maxTokens ?? defaultMaxTokens,
      messages: [
        { role: "system", content: input.systemPrompt },
        { role: "user", content },
      ],
    };
    if (effort === "none") {
      body.thinking = { type: "disabled" };
    } else if (effort) {
      body.reasoning_effort = effort;
    }

    const headers: Record<string, string> = {
      "Content-Type": "application/json",
      ...this.extraHeaders,
    };
    if (this.apiKey) {
      headers.Authorization = `Bearer ${this.apiKey}`;
    }

    const resp = await this.fetchFn(this.endpoint, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal,
    });

    if (!resp.ok) {
      const errText = await resp.text().catch(() => "");
      throw new Error(
        `Vision API HTTP ${resp.status}: ${redactSecrets(errText).slice(0, 300)}`,
      );
    }

    if (!resp.body) {
      throw new Error("Vision API returned an empty response body");
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let nl = buffer.indexOf("\n");
        while (nl !== -1) {
          const line = buffer.slice(0, nl);
          buffer = buffer.slice(nl + 1);
          const delta = extractSseDelta(line);
          if (delta) yield delta;
          nl = buffer.indexOf("\n");
        }
      }
      if (buffer.trim()) {
        const delta = extractSseDelta(buffer);
        if (delta) yield delta;
      }
    } finally {
      reader.releaseLock();
    }
  }
}
