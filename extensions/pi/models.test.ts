import { describe, expect, test } from "bun:test"
import p1 from "../opencode/fixtures/p1.json"
import taichi from "./fixtures/taichi.json"
import { FALLBACK_CONTEXT, toPiModels } from "./models.ts"

const byId = (listing: any) => Object.fromEntries(toPiModels(listing).map((m) => [m.id, m]))

describe("toPiModels", () => {
  test("on/off template kwarg becomes chat-template thinking with off and medium only", () => {
    const tiel = byId(p1)["cyber-tiel"]
    expect(tiel.reasoning).toBe(true)
    expect(tiel.compat).toMatchObject({
      thinkingFormat: "chat-template",
      supportsReasoningEffort: false,
      chatTemplateKwargs: { enable_thinking: { $var: "thinking.enabled" } },
      maxTokensField: "max_tokens",
    })
    expect(tiel.thinkingLevelMap).toEqual({ minimal: null, low: null, high: null, xhigh: null, max: null })
    expect(tiel.contextWindow).toBe(131072)
    expect(tiel.maxTokens).toBe(65536)
  })

  test("Qwen effort rungs: high selects xhigh, missing rungs are hidden", () => {
    const strata = byId(p1)["qwen38-coder-strata"]
    expect(strata.compat).toMatchObject({ thinkingFormat: "openai", supportsReasoningEffort: true })
    expect(strata.thinkingLevelMap).toEqual({
      off: "none", minimal: null, low: "low", medium: "medium", high: "xhigh", xhigh: "xhigh", max: null,
    })
  })

  test("taichi listing: video skipped, vision kept, every pi map matches what pi used before", () => {
    const models = byId(taichi)
    expect(Object.keys(models).sort()).toEqual([
      "coder390", "cybertiel", "hemmingway-1.5", "inkling-2-mini", "qwen38fn", "ultimate-heretic", "ultimate-heretic-sly",
    ])
    // The hand-written client.thinkingLevelMap values these replace.
    expect(models["inkling-2-mini"].thinkingLevelMap).toMatchObject({
      off: "none", minimal: "minimal", low: "low", medium: "medium", high: "high",
    })
    expect(models["ultimate-heretic"].thinkingLevelMap).toMatchObject({ off: "off", low: "low", medium: "medium", high: "xhigh" })
    expect(models["inkling-2-mini"].input).toEqual(["text", "image"])
    expect(models["inkling-2-mini"].contextWindow).toBe(262144)
    expect(models["coder390"].input).toEqual(["text"])
  })

  test("unknown thinking shapes and bare listings leave thinking off", () => {
    const [custom, bare] = toPiModels({
      data: [
        { id: "custom", meta: { llamaswap: { llms: { reasoning: { levels: [{ id: "deep", body: { think: 9 } }] } } } } },
        { id: "bare" },
      ],
    })
    expect(custom.reasoning).toBe(false)
    expect(bare.reasoning).toBe(false)
    expect(bare.contextWindow).toBe(FALLBACK_CONTEXT)
    expect("thinkingLevelMap" in bare).toBe(false)
  })
})
