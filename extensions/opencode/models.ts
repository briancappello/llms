/**
 * Map a llama-swap /v1/models listing to OpenCode model definitions.
 *
 * llms renders each model's capabilities (context, modalities, tools) into
 * llama-swap's own `capabilities` block, and its thinking levels, presets and
 * output limit under `metadata.llms`, which llama-swap lists as
 * `meta.llamaswap.llms`. This module only reads that listing; it never talks
 * to a model.
 */

export interface Endpoint {
  name?: string
  baseURL: string
  apiKey?: string
}

interface Patch {
  id: string
  body: Record<string, unknown>
}

interface LlmsMeta {
  schema?: number
  output_tokens?: number
  reasoning?: { levels?: Patch[]; default?: string }
  presets?: Patch[]
}

export interface ListedModel {
  id: string
  name?: string
  context_length?: number
  architecture?: { input_modalities?: string[]; output_modalities?: string[] }
  capabilities?: Record<string, unknown>
  meta?: { llamaswap?: { capability?: string; llms?: LlmsMeta } }
}

// Without a listed context, assume a small window rather than OpenCode's
// 200k default: compaction then triggers early instead of the server
// rejecting an oversized prompt.
export const FALLBACK_CONTEXT = 32768
const MODALITIES = new Set(["text", "image", "audio", "video"])

function servesChat(model: ListedModel): boolean {
  const out = model.architecture?.output_modalities
  if (out) {
    const caps = model.capabilities ?? {}
    return out.includes("text") && caps.embeddings !== true && caps.reranker !== true
  }
  const capability = model.meta?.llamaswap?.capability
  return capability === undefined || capability === "chat"
}

function patches(value: unknown): Patch[] {
  if (!Array.isArray(value)) return []
  return value.filter(
    (item): item is Patch =>
      typeof item?.id === "string" && item.id !== "" && typeof item.body === "object" && item.body !== null,
  )
}

export function toModels(providerID: string, listing: { data?: ListedModel[] }) {
  return (listing.data ?? []).filter(servesChat).map((model) => {
    const llms = model.meta?.llamaswap?.llms ?? {}
    const context = model.context_length && model.context_length > 0 ? model.context_length : FALLBACK_CONTEXT
    const output = llms.output_tokens && llms.output_tokens > 0 ? llms.output_tokens : Math.min(context, 32000)
    const input = (model.architecture?.input_modalities ?? ["text"]).filter((m) => MODALITIES.has(m))
    const levels = patches(llms.reasoning?.levels)
    const seen = new Set<string>()
    const variants = [...levels, ...patches(llms.presets)]
      .filter((v) => !seen.has(v.id) && seen.add(v.id))
      .map((v) => ({ id: v.id, body: v.body }))
    const fallback = levels.find((level) => level.id === llms.reasoning?.default)
    return {
      id: model.id,
      modelID: model.id,
      providerID,
      name: model.name || model.id,
      capabilities: {
        tools: model.capabilities?.function_calling === true,
        input: input.length ? input : ["text"],
        output: ["text"],
      },
      // Every server behind llms reads max_tokens; not all read
      // max_completion_tokens, OpenCode's default for OpenAI Chat.
      compatibility: { maxTokensField: "max_tokens" },
      ...(fallback ? { body: fallback.body } : {}),
      variants,
      time: { released: 0 },
      cost: [],
      status: "active",
      enabled: true,
      limit: { context, output: Math.min(output, context) },
    }
  })
}

export function toProvider(providerID: string, endpoint: Endpoint) {
  return {
    id: providerID,
    name: endpoint.name || providerID,
    activation: "enabled",
    package: "@opencode/ai/providers/openai-compatible",
    settings: {
      baseURL: endpoint.baseURL,
      ...(endpoint.apiKey ? { apiKey: endpoint.apiKey } : {}),
    },
  }
}
