#!/usr/bin/env python3
"""Smarts probe: send every prompt in prompts.json to one model and save the replies.

    run.py MODEL [--set v1|v2] [--endpoint http://127.0.0.1:18080/v1] [--out results/quality/smarts/<date>/MODEL.json]

Requests carry only the model and the message: the model's configured defaults (sampler, reasoning
effort) apply, and there is no max_tokens, so a thinking model finishes on its own. One request at a
time, never retried (a failure is recorded and the next prompt runs). Resumable: prompts already in
OUT are skipped. --set picks the prompt set (v1: prompts.json, 8 prompts; v2: prompts-v2.json, 16); the
set is stored in OUT under "_meta" and a file of another set is refused, so v1 and v2 never mix.
--effort E adds "reasoning_effort": E to every request (an override of the configured default); it is
stored in "_meta" too, and a file run at another effort is refused. --thinking-budget N adds
"thinking_token_budget": N (Radiance closes the reasoning block at N tokens), stored and checked the same way.
--api-key KEY (or $SMARTS_API_KEY) authenticates against a server that needs a bearer key.
"""
import argparse, datetime, json, os, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))


def load_prompts(name):
    """The prompt list of set v1 (prompts.json) or v2 (prompts-v2.json)."""
    if name == "v1":
        return json.load(open(os.path.join(HERE, "prompts.json")))
    d = json.load(open(os.path.join(HERE, f"prompts-{name}.json")))
    assert d["version"] == name
    return d["prompts"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--endpoint", default="http://127.0.0.1:18080/v1")
    ap.add_argument("--out")
    ap.add_argument("--set", default="v1", choices=["v1", "v2"], help="prompt set (default v1)")
    ap.add_argument("--effort", help="send this reasoning_effort (default: none sent, the model's configured default)")
    ap.add_argument("--thinking-budget", type=int,
                    help="send thinking_token_budget N: the engine closes the reasoning block at N tokens")
    ap.add_argument("--api-key", default=os.environ.get("SMARTS_API_KEY"),
                    help="sent as Authorization: Bearer KEY (or $SMARTS_API_KEY); never written to OUT")
    ap.add_argument("--only", help="comma-separated prompt ids to run (e.g. one test prompt first)")
    ap.add_argument("--timeout", type=float, default=3600.0,
                    help="per request, seconds (a thinking DeepSeek reply took up to ~5 min)")
    a = ap.parse_args()
    out_path = a.out or os.path.join(REPO, "results/quality/smarts",
                                     datetime.date.today().isoformat(), f"{a.model}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    prompts = load_prompts(a.set)
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    got = out.get("_meta", {}).get("set", "v1") if out else a.set
    if got != a.set:
        sys.exit(f"{out_path} holds prompt set {got}, not {a.set}: use another --out")
    meta = {"set": a.set, "effort": a.effort, "thinking_budget": a.thinking_budget}
    old = {k: out.get("_meta", {}).get(k) for k in ("effort", "thinking_budget")}
    if out and old != {k: meta[k] for k in old}:
        sys.exit(f"{out_path} was run with {old}, not effort={a.effort} thinking_budget={a.thinking_budget}: use another --out")
    out["_meta"] = meta
    only = set(a.only.split(",")) if a.only else None
    for p in prompts:
        if p["id"] in out and "error" not in out[p["id"]]:
            continue
        if only and p["id"] not in only:
            continue
        body = {"model": a.model, "messages": [{"role": "user", "content": p["prompt"]}]}
        if a.effort:
            body["reasoning_effort"] = a.effort
        if a.thinking_budget is not None:
            body["thinking_token_budget"] = a.thinking_budget
        t0 = time.time()
        req = urllib.request.Request(a.endpoint + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json",
                                              **({"authorization": f"Bearer {a.api_key}"} if a.api_key else {})})
        try:
            d = json.load(urllib.request.urlopen(req, timeout=a.timeout))
            m = d["choices"][0]["message"]
            out[p["id"]] = {"content": m.get("content"),
                            "reasoning": m.get("reasoning_content") or m.get("reasoning"),
                            "finish": d["choices"][0].get("finish_reason"), "usage": d.get("usage"),
                            "timings": d.get("timings"), "wall_s": round(time.time() - t0, 1)}
        except Exception as e:
            out[p["id"]] = {"error": repr(e), "wall_s": round(time.time() - t0, 1)}
        r = out[p["id"]]
        print(a.model, p["id"], r.get("finish"), (r.get("usage") or {}).get("completion_tokens"),
              r["wall_s"], "s", r.get("error", ""), flush=True)
        json.dump(out, open(out_path, "w"), indent=1, ensure_ascii=False)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
