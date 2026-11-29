import { describe, expect, test } from "bun:test"
import p1 from "./fixtures/p1.json"
import { FALLBACK_CONTEXT, toModels, toProvider } from "./models.ts"

describe("toModels", () => {
  test("p1 listing: limits, tools and thinking levels as variants", () => {
    const [tiel, strata] = toModels("p1", p1)
    expect(tiel.id).toBe("cyber-tiel")
    expect(tiel.limit).toEqual({ context: 131072, output: 65536 })
    expect(tiel.capabilities).toEqual({ tools: true, input: ["text"], output: ["text"] })
    expect(tiel.variants).toEqual([
      { id: "off", body: { chat_template_kwargs: { enable_thinking: false } } },
      { id: "on", body: { chat_template_kwargs: { enable_thinking: true } } },
    ])
    expect(tiel.compatibility).toEqual({ maxTokensField: "max_tokens" })
    expect(strata.variants.map((v) => v.id)).toEqual(["none", "low", "medium", "xhigh"])
    expect(strata.limit.context).toBe(262144)
  })

  test("default level becomes the base body; presets follow levels", () => {
    const [model] = toModels("taichi", {
      data: [{
        id: "m",
        context_length: 1000,
        architecture: { input_modalities: ["text", "image"], output_modalities: ["text"] },
        meta: { llamaswap: { llms: {
          output_tokens: 4000,
          reasoning: { default: "low", levels: [{ id: "none", body: { reasoning_effort: "none" } },
                                                { id: "low", body: { reasoning_effort: "low" } }] },
          presets: [{ id: "precise", body: { temperature: 0.2 } }, { id: "low", body: { x: 1 } }],
        } } },
      }],
    })
    expect(model.body).toEqual({ reasoning_effort: "low" })
    expect(model.variants.map((v) => v.id)).toEqual(["none", "low", "precise"])
    expect(model.limit).toEqual({ context: 1000, output: 1000 })
    expect(model.capabilities.input).toEqual(["text", "image"])
    expect(model.capabilities.tools).toBe(false)
  })

  test("non-chat models are skipped; bare listings still work", () => {
    const models = toModels("x", {
      data: [
        { id: "video", architecture: { input_modalities: ["text"], output_modalities: ["video"] } },
        { id: "embed", architecture: { output_modalities: ["text"] }, capabilities: { embeddings: true } },
        { id: "old-video", meta: { llamaswap: { capability: "video" } } },
        { id: "bare" },
      ],
    })
    expect(models.map((m) => m.id)).toEqual(["bare"])
    expect(models[0].limit.context).toBe(FALLBACK_CONTEXT)
    expect(models[0].variants).toEqual([])
    expect("body" in models[0]).toBe(false)
  })
})

test("toProvider sends the key only when set", () => {
  expect(toProvider("p1", { baseURL: "http://h/v1" }).settings).toEqual({ baseURL: "http://h/v1" })
  expect(toProvider("t", { baseURL: "http://h/v1", apiKey: "k", name: "T" })).toMatchObject({
    name: "T", activation: "enabled", settings: { apiKey: "k" },
  })
})
