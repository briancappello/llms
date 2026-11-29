/**
 * OpenCode server plugin: one provider per llama-swap endpoint, with models,
 * limits, thinking levels and presets read from its /v1/models listing.
 *
 *   "plugins": [{
 *     "package": "/home/brian/dev/llms/extensions/opencode",
 *     "options": {
 *       "refreshSeconds": 60,
 *       "endpoints": {
 *         "p1": { "name": "p1", "baseURL": "http://127.0.0.1:18080/v1" },
 *         "taichi": { "baseURL": "http://taichi:4096/v1", "apiKey": "{file:~/.config/llama-swap/taichi-api-key}" }
 *       }
 *     }
 *   }]
 *
 * The last good listing of each endpoint is kept in plugin storage, so a host
 * that is down at startup still shows its models, and a failed refresh never
 * empties a provider.
 */
import { toModels, toProvider, type Endpoint } from "./models.ts"

// Plugin.define is the identity function; exporting the object directly keeps
// this package free of dependencies.
export default {
  id: "llms.llama-swap",
  async setup(ctx: any) {
    const endpoints = (ctx.options?.endpoints ?? {}) as Record<string, Endpoint>
    const refreshMs = Math.max(10, Number(ctx.options?.refreshSeconds ?? 60)) * 1000
    const listings = new Map<string, { data?: unknown[] }>()

    for (const id of Object.keys(endpoints)) {
      const cached = await ctx.storage.get(`listing/${id}`)
      if (cached && typeof cached === "object") listings.set(id, cached as { data?: unknown[] })
    }

    await ctx.provider.transform((editor: any) => {
      for (const [id, endpoint] of Object.entries(endpoints)) {
        const listing = listings.get(id)
        if (!listing) continue
        editor.add({ info: toProvider(id, endpoint), models: toModels(id, listing as any) })
      }
    })

    const fetchOne = async (id: string, endpoint: Endpoint) => {
      const headers: Record<string, string> = endpoint.apiKey ? { Authorization: `Bearer ${endpoint.apiKey.trim()}` } : {}
      const response = await fetch(`${endpoint.baseURL.replace(/\/+$/, "")}/models`, {
        headers,
        signal: AbortSignal.timeout(5000),
      })
      if (!response.ok) throw new Error(`${id}: GET /models returned ${response.status}`)
      const listing = (await response.json()) as { data?: unknown[] }
      if (!Array.isArray(listing?.data)) throw new Error(`${id}: /models has no data list`)
      return listing
    }

    const refresh = async () => {
      let changed = false
      await Promise.all(
        Object.entries(endpoints).map(async ([id, endpoint]) => {
          try {
            const listing = await fetchOne(id, endpoint)
            // Status fields change on every load and unload; only the
            // definitions matter for the catalog.
            const stable = { data: listing.data!.map(({ status, ...rest }: any) => rest) }
            if (JSON.stringify(stable) === JSON.stringify(listings.get(id))) return
            listings.set(id, stable)
            await ctx.storage.set(`listing/${id}`, stable)
            changed = true
          } catch (error) {
            console.warn(`[llms.llama-swap] keeping last listing for ${id}: ${error}`)
          }
        }),
      )
      if (changed) await ctx.provider.reload()
    }

    await refresh()
    const timer = setInterval(() => void refresh(), refreshMs)
    return () => clearInterval(timer)
  },
}
