#!/usr/bin/env python3
"""Smarts probe: send every prompt in prompts.json to one model and save the replies.

    run.py MODEL [--endpoint http://127.0.0.1:18080/v1] [--out results/quality/smarts/<date>/MODEL.json]

Requests carry only the model and the message: the model's configured defaults (sampler, reasoning
effort) apply, and there is no max_tokens, so a thinking model finishes on its own. One request at a
time, never retried (a failure is recorded and the next prompt runs). Resumable: prompts already in
OUT are skipped.
"""
import argparse, datetime, json, os, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--endpoint", default="http://127.0.0.1:18080/v1")
    ap.add_argument("--out")
    ap.add_argument("--timeout", type=float, default=3600.0,
                    help="per request, seconds (a thinking DeepSeek reply took up to ~5 min)")
    a = ap.parse_args()
    out_path = a.out or os.path.join(REPO, "results/quality/smarts",
                                     datetime.date.today().isoformat(), f"{a.model}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    prompts = json.load(open(os.path.join(HERE, "prompts.json")))
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for p in prompts:
        if p["id"] in out and "error" not in out[p["id"]]:
            continue
        body = {"model": a.model, "messages": [{"role": "user", "content": p["prompt"]}]}
        t0 = time.time()
        req = urllib.request.Request(a.endpoint + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json"})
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
