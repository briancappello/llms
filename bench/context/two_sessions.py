#!/usr/bin/env python3
"""Two deep sessions at once: do both fit the KV pool, and do both stay cached?

Builds two haystacks of DEPTH tokens from disjoint slices of a corpus (no shared prefix), each with
its own needle, and sends them at the same time (turn 1). Then sends each session a follow-up turn
(turn 1 + its reply + a new question) one after the other: if both contexts stayed in the pool, the
follow-ups prefill only the new tokens, so their latency is seconds, not a full re-prefill.
Reads /metrics before and after for vLLM's preemption counter.

Usage:
  two_sessions.py --url http://127.0.0.1:18080/v1 --tokenize http://localhost:PORT/tokenize \
      --metrics http://localhost:PORT/metrics --model M --corpus FILE --depth 250000 --out OUT.json
"""
import argparse, json, re, sys, threading, time, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "quality"))
import niah  # noqa: E402

CODES = ["7429-XKQ", "3816-PLM"]
FOLLOW = ("\n\nNow, in two or three sentences, describe what the code just before that access code "
          "note does.")


def metric(url, name):
    if not url:
        return None
    text = urllib.request.urlopen(url, timeout=30).read().decode()
    vals = [float(m.group(1)) for m in re.finditer(rf"^{re.escape(name)}(?:{{[^}}]*}})? ([0-9.e+]+)$", text, re.M)]
    return sum(vals) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--tokenize", required=True)
    ap.add_argument("--metrics", default=None)
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--depth", type=int, default=250000)
    ap.add_argument("--position", type=float, default=0.5)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    niah.MODEL = args.model

    corpus = open(args.corpus, encoding="utf-8", errors="replace").read()
    half = len(corpus) // 2
    sessions = []
    for i, code in enumerate(CODES):
        base = niah.trim_to_tokens(args.tokenize, corpus[i * half:(i + 1) * half], args.depth)
        cut = int(len(base) * args.position)
        needle = niah.NEEDLE.replace(niah.ANSWER, code)
        sessions.append({"code": code, "messages": [
            {"role": "user", "content": base[:cut] + needle + base[cut:] + niah.QUESTION}]})

    def ask(s, key):
        t = time.time()
        d = niah.post(args.url, {"model": args.model, "messages": s["messages"],
                                 "max_tokens": args.max_tokens, "temperature": 0.0})
        msg = d["choices"][0]["message"]
        s[key] = {"latency_s": round(time.time() - t, 1), "finish": d["choices"][0]["finish_reason"],
                  "usage": d.get("usage"), "content": (msg.get("content") or "")[:600],
                  "found": s["code"] in (msg.get("content") or "")}
        return msg

    pre0 = metric(args.metrics, "vllm:num_preemptions_total")
    t0 = time.time()
    replies = [None, None]

    def turn1(i):
        replies[i] = ask(sessions[i], "turn1")

    threads = [threading.Thread(target=turn1, args=(i,)) for i in range(2)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    turn1_wall = round(time.time() - t0, 1)
    for s, msg in zip(sessions, replies):
        s["messages"] += [{"role": "assistant", "content": msg.get("content") or ""},
                          {"role": "user", "content": FOLLOW}]
    for s in sessions:
        h0 = metric(args.metrics, "vllm:prefix_cache_hits_total")
        ask(s, "turn2")
        h1 = metric(args.metrics, "vllm:prefix_cache_hits_total")
        s["turn2"]["prefix_cache_hit_tokens"] = None if h0 is None else int(h1 - h0)
        s["turn2"].pop("found")
    pre1 = metric(args.metrics, "vllm:num_preemptions_total")

    out = {"depth": args.depth, "position": args.position, "turn1_wall_s": turn1_wall,
           "preemptions": None if pre0 is None else pre1 - pre0,
           "sessions": [{k: v for k, v in s.items() if k != "messages"} for s in sessions]}
    print(json.dumps(out, indent=2))
    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
