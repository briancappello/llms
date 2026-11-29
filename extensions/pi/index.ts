/**
 * pi providers discovered from llama-swap listings rendered by `llms render`.
 *
 * - `llama-swap`: this host, at `client_url` from llms settings.json.
 * - one provider per entry of `endpoints.json` in the llms config directory,
 *   for other hosts: { "taichi": { "baseURL": "...", "apiKeyFile": "..." } }
 *
 * The last good listing of each provider is cached, so a host that is down
 * at startup still lists its models. `llms ensure-clients` adds this
 * extension to pi's settings.json.
 */
import { mkdirSync, readFileSync, writeFileSync } from "node:fs"
import { homedir, hostname } from "node:os"
import { join } from "node:path"
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent"
import { toPiModels, type ListedModel } from "./models.ts"

interface Endpoint {
  name?: string
  baseURL: string
  apiKeyFile?: string
}

type Listing = { data?: ListedModel[] }

const home = homedir()
const expand = (path: string) => (path.startsWith("~/") ? join(home, path.slice(2)) : path)
const configDir = process.env.LLMS_CONFIG_DIR
  ? expand(process.env.LLMS_CONFIG_DIR)
  : join(process.env.XDG_CONFIG_HOME || join(home, ".config"), "llms")
const cacheDir = join(process.env.XDG_CACHE_HOME || join(home, ".cache"), "llms")

function readJSON(path: string): any {
  try {
    return JSON.parse(readFileSync(path, "utf8"))
  } catch {
    return undefined
  }
}

function endpoints(): Record<string, Endpoint> {
  const settings = readJSON(join(configDir, "settings.json")) ?? {}
  const local = typeof settings.client_url === "string" ? settings.client_url : "http://127.0.0.1:18080/v1"
  const remote = readJSON(join(configDir, "endpoints.json")) ?? {}
  return { "llama-swap": { name: `llama-swap (${hostname()})`, baseURL: local }, ...remote }
}

async function fetchListing(endpoint: Endpoint, apiKey: string | undefined, signal: AbortSignal): Promise<Listing> {
  const response = await fetch(`${endpoint.baseURL.replace(/\/+$/, "")}/models`, {
    headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : {},
    signal,
  })
  if (!response.ok) throw new Error(`GET /models returned ${response.status}`)
  const listing = (await response.json()) as Listing
  if (!Array.isArray(listing?.data)) throw new Error("/models has no data list")
  return listing
}

export default async function (pi: ExtensionAPI) {
  await Promise.all(
    Object.entries(endpoints()).map(async ([id, endpoint]) => {
      const cachePath = join(cacheDir, `pi-${id}.json`)
      let apiKey: string | undefined
      try {
        apiKey = endpoint.apiKeyFile ? readFileSync(expand(endpoint.apiKeyFile), "utf8").trim() : undefined
      } catch {
        return // no key on this machine: the host is not ours to use here
      }
      const save = (listing: Listing) => {
        mkdirSync(cacheDir, { recursive: true })
        writeFileSync(cachePath, JSON.stringify(listing))
        return toPiModels(listing)
      }
      let models
      try {
        models = save(await fetchListing(endpoint, apiKey, AbortSignal.timeout(3000)))
      } catch {
        const cached = readJSON(cachePath)
        if (!cached) return // never reached: register nothing rather than fail startup
        models = toPiModels(cached)
      }
      pi.registerProvider(id, {
        name: endpoint.name || id,
        baseUrl: endpoint.baseURL,
        apiKey: apiKey ?? "none",
        api: "openai-completions",
        models,
        refreshModels: async ({ signal }) => {
          try {
            models = save(await fetchListing(endpoint, apiKey, signal))
          } catch {
            // Keep the last good list while the host is down or restarting.
          }
          return models
        },
      })
    }),
  )
}
