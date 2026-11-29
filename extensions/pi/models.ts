/**
 * Map a llama-swap /v1/models listing, as rendered by `llms render`, to pi
 * chat model definitions.
 *
 * Each listed thinking level is a request-body patch. pi selects thinking
 * through its own compat formats, so two shapes are translated:
 *
 * - effort words in one field (`reasoning_effort`): thinkingFormat "openai";
 *   pi sends thinkingLevelMap[level], and thinkingLevelMap.off when off.
 * - an on/off chat template kwarg: thinkingFormat "chat-template" with the
 *   kwarg bound to `thinking.enabled`; only off and medium are offered.
 *
 * Other shapes have no pi equivalent and leave thinking off. Presets are
 * OpenCode variants; pi has no per-model variants, so they are not mapped.
 */

const PI_LEVELS = ["off", "minimal", "low", "medium", "high", "xhigh", "max"] as const
type PiLevel = (typeof PI_LEVELS)[number]
type LevelMap = Partial<Record<PiLevel, string | null>>

interface Patch {
  id: string
  body: Record<string, unknown>
}

export interface ListedModel {
  id: string
  name?: string
  context_length?: number
  architecture?: { input_modalities?: string[]; output_modalities?: string[] }
  capabilities?: Record<string, unknown>
  meta?: { llamaswap?: { capability?: string; llms?: { output_tokens?: number; reasoning?: { levels?: Patch[] } } } }
}

export const FALLBACK_CONTEXT = 32768

const BASE_COMPAT = {
  supportsDeveloperRole: false,
  supportsStore: false,
  supportsStrictMode: false,
  maxTokensField: "max_tokens" as const,
}

function servesChat(model: ListedModel): boolean {
  const out = model.architecture?.output_modalities
  if (out) {
    const caps = model.capabilities ?? {}
    return out.includes("text") && caps.embeddings !== true && caps.reranker !== true
  }
  const capability = model.meta?.llamaswap?.capability
  return capability === undefined || capability === "chat"
}

function onlyKey(body: Record<string, unknown>): string | undefined {
  const keys = Object.keys(body)
  return keys.length === 1 ? keys[0] : undefined
}

/** Effort words sent in reasoning_effort, keyed by the pi level that selects them. */
function effortMap(levels: Patch[]): LevelMap | undefined {
  if (!levels.every((l) => onlyKey(l.body) === "reasoning_effort" && typeof l.body.reasoning_effort === "string")) {
    return undefined
  }
  const words = levels.map((l) => l.body.reasoning_effort as string)
  const map: LevelMap = Object.fromEntries(PI_LEVELS.map((level) => [level, null]))
  for (const level of PI_LEVELS) if (level !== "off" && words.includes(level)) map[level] = level
  map.off = words.find((w) => w === "none" || w === "off") ?? null
  // pi's "high" is the usual top choice; give it the strongest rung when the
  // template has no "high" of its own (Qwen's rungs are low/medium/xhigh).
  if (map.high === null) map.high = [...words].reverse().find((w) => w === "xhigh" || w === "max") ?? null
  return Object.values(map).some((v) => v !== null && v !== map.off) ? map : undefined
}

/** The chat template kwarg toggled by an off/on pair, if that is the shape. */
function toggleKwarg(levels: Patch[]): string | undefined {
  if (levels.length !== 2) return undefined
  const kwargs = levels.map((l) => (onlyKey(l.body) === "chat_template_kwargs" ? l.body.chat_template_kwargs : undefined))
  const names = kwargs.map((k) => (k && typeof k === "object" ? onlyKey(k as Record<string, unknown>) : undefined))
  if (!names[0] || names[0] !== names[1]) return undefined
  const values = kwargs.map((k) => (k as Record<string, unknown>)[names[0]!])
  return values.includes(true) && values.includes(false) ? names[0] : undefined
}

export function toPiModels(listing: { data?: ListedModel[] }) {
  return (listing.data ?? []).filter(servesChat).map((model) => {
    const llms = model.meta?.llamaswap?.llms ?? {}
    const contextWindow = model.context_length && model.context_length > 0 ? model.context_length : FALLBACK_CONTEXT
    const output = llms.output_tokens && llms.output_tokens > 0 ? llms.output_tokens : Math.min(contextWindow, 32000)
    const input = (model.architecture?.input_modalities ?? ["text"]).filter((m) => m === "text" || m === "image")
    const levels = (llms.reasoning?.levels ?? []).filter(
      (l): l is Patch => typeof l?.id === "string" && typeof l?.body === "object" && l.body !== null,
    )
    const base = {
      id: model.id,
      name: model.name || model.id,
      input: (input.length ? input : ["text"]) as ("text" | "image")[],
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow,
      maxTokens: Math.min(output, contextWindow),
    }
    const efforts = effortMap(levels)
    if (efforts) {
      return { ...base, reasoning: true, thinkingLevelMap: efforts,
               compat: { ...BASE_COMPAT, thinkingFormat: "openai" as const, supportsReasoningEffort: true } }
    }
    const kwarg = toggleKwarg(levels)
    if (kwarg) {
      return {
        ...base,
        reasoning: true,
        // Unmapped levels stay available; null hides them. Off and medium remain.
        thinkingLevelMap: { minimal: null, low: null, high: null, xhigh: null, max: null } as LevelMap,
        compat: { ...BASE_COMPAT, thinkingFormat: "chat-template" as const, supportsReasoningEffort: false,
                  chatTemplateKwargs: { [kwarg]: { $var: "thinking.enabled" } } },
      }
    }
    return { ...base, reasoning: false, compat: { ...BASE_COMPAT, supportsReasoningEffort: false } }
  })
}
