import copy, json, random

SPEC = """\
Write a Python function `assemble(chunks: list[dict]) -> dict` that folds the parsed `data:` payloads of one
streamed chat-completion response (in arrival order) into the final assistant message. The spec:

1. Every chunk has a `choices` list. Only the element whose `index` is 0 matters; ignore every other choice.
   A chunk may have an empty `choices` list (the usage chunk) or no choice with index 0.
2. A choice has a `delta` object and a `finish_reason` (a string or null). Any key of `delta` may be absent or null.
3. `delta.role`: the first non-null value seen is the message role; if none is ever seen, the role is "assistant".
4. `delta.content` and `delta.reasoning_content`: strings, concatenated in arrival order. The result field is
   null if no non-null piece ever arrived, and "" if only empty strings arrived.
5. `delta.tool_calls`: a list of partial calls `{"index": int, "id": str?, "type": str?,
   "function": {"name": str?, "arguments": str?}?}`. Pieces with the same `index` belong to one call.
   For `id`, `type` and `function.name` the first non-null value wins (later values are ignored);
   `function.arguments` pieces are concatenated in arrival order. A call's `type` defaults to "function",
   its `name` to "" and its `arguments` to "" if never given; its `id` stays null if never given.
   Indexes need not be contiguous or arrive in order.
6. `finish_reason`: the last non-null value seen for choice 0, else null.
7. `usage`: the last non-null top-level `usage` object of any chunk, else null.

Return exactly these keys:
{"role": str, "content": str | None, "reasoning_content": str | None,
 "tool_calls": [ {"id": str | None, "type": str, "function": {"name": str, "arguments": str}} ] | None,
 "finish_reason": str | None, "usage": dict | None}
`tool_calls` is sorted by `index` (the index itself is not in the output) and is null when no tool-call piece
arrived. Do not mutate the input. Reply with only the function in one python code block."""


def assemble(chunks):
    role = content = reasoning = finish = usage = None
    calls = {}
    for ch in chunks:
        if ch.get("usage") is not None:
            usage = ch["usage"]
        for c in ch.get("choices") or []:
            if c.get("index") != 0:
                continue
            d = c.get("delta") or {}
            if role is None and d.get("role") is not None:
                role = d["role"]
            if d.get("content") is not None:
                content = (content or "") + d["content"]
            if d.get("reasoning_content") is not None:
                reasoning = (reasoning or "") + d["reasoning_content"]
            for tc in d.get("tool_calls") or []:
                e = calls.setdefault(tc["index"], {"id": None, "type": None, "name": None, "arguments": ""})
                if e["id"] is None and tc.get("id") is not None:
                    e["id"] = tc["id"]
                if e["type"] is None and tc.get("type") is not None:
                    e["type"] = tc["type"]
                f = tc.get("function") or {}
                if e["name"] is None and f.get("name") is not None:
                    e["name"] = f["name"]
                if f.get("arguments") is not None:
                    e["arguments"] += f["arguments"]
            if c.get("finish_reason") is not None:
                finish = c["finish_reason"]
    tcs = None
    if calls:
        tcs = [{"id": e["id"], "type": e["type"] or "function",
                "function": {"name": e["name"] or "", "arguments": e["arguments"]}}
               for _, e in sorted(calls.items())]
    return {"role": role or "assistant", "content": content, "reasoning_content": reasoning,
            "tool_calls": tcs, "finish_reason": finish, "usage": usage}


def split(rng, s):
    """Random pieces of s (possibly with empty strings)."""
    out, i = [], 0
    while i < len(s):
        k = rng.randint(0, 6)
        out.append(s[i:i + k]); i += k
    return out


def random_stream(rng):
    """A random stream: chunks, built so that the reference defines the answer."""
    chunks = []
    def mk(delta=None, finish=None, index=0, extra_choices=False):
        chs = [{"index": index, "delta": delta if delta is not None else {}, "finish_reason": finish}]
        if extra_choices:
            chs.append({"index": 1, "delta": {"content": "NOISE", "role": "user"}, "finish_reason": "length"})
            rng.shuffle(chs)
        return {"id": "c1", "object": "chat.completion.chunk", "choices": chs}
    if rng.random() < 0.8:
        chunks.append(mk({"role": "assistant", "content": rng.choice([None, ""])}))
    events = []
    if rng.random() < 0.5:
        events += [("reasoning_content", p) for p in split(rng, "Let me think about it. " * rng.randint(1, 3))]
    if rng.random() < 0.7:
        events += [("content", p) for p in split(rng, "Héllo — the answer is 42.\n")]
    ncalls = rng.choice([0, 0, 1, 2, 3])
    idxs = rng.sample(range(5), ncalls)
    for ci, idx in enumerate(idxs):
        args = json.dumps({"path": f"src/f{ci}.py", "n": ci, "s": "a\"b"})
        pieces = split(rng, args) or [""]
        first = {"index": idx, "function": {"name": f"tool_{ci}", "arguments": pieces[0]}}
        if rng.random() < 0.9:
            first["id"] = f"call_{ci}"
        if rng.random() < 0.7:
            first["type"] = "function"
        tail = []
        for p in pieces[1:]:
            t = {"index": idx, "function": {"arguments": p}}
            if rng.random() < 0.2:
                t["id"] = "LATER_ID_IGNORED"; t["function"]["name"] = "LATER_NAME_IGNORED"
            if rng.random() < 0.2:
                t["function"]["name"] = None
            tail.append(t)
        events += [("tool", first)] + [("tool", t) for t in tail]
    # interleave while keeping each stream's own order: stable random merge
    keyed = {}
    for e in events:
        keyed.setdefault((e[0], e[1]["index"]) if e[0] == "tool" else e[0], []).append(e)
    queues = list(keyed.values()); merged = []
    while queues:
        q = rng.choice(queues); merged.append(q.pop(0))
        if not q: queues.remove(q)
    while merged:
        delta = {}
        for _ in range(rng.randint(1, 3)):
            if not merged:
                break
            kind, val = merged[0]
            if kind == "tool":
                delta.setdefault("tool_calls", []).append(val)
            elif kind in delta:
                break
            else:
                delta[kind] = val
            merged.pop(0)
        if rng.random() < 0.15:
            delta["content"] = delta.get("content")  # explicit null or keep
        chunks.append(mk(delta, extra_choices=rng.random() < 0.15))
        if rng.random() < 0.1:
            chunks.append({"id": "c1", "choices": []})
    fin = rng.choice(["stop", "tool_calls", "length", None])
    chunks.append(mk({}, finish=fin))
    if rng.random() < 0.3:
        chunks.append(mk({}, finish=None))
    if rng.random() < 0.6:
        chunks.append({"id": "c1", "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": rng.randint(1, 99)}})
    return chunks


def fixed_cases():
    C = lambda delta, fin=None, idx=0: {"choices": [{"index": idx, "delta": delta, "finish_reason": fin}]}
    cases = []
    cases.append(("empty-stream", []))
    cases.append(("text-only", [C({"role": "assistant"}), C({"content": "Hel"}), C({"content": "lo"}), C({}, "stop"),
                                {"choices": [], "usage": {"total_tokens": 5}}]))
    cases.append(("only-empty-content", [C({"role": "assistant", "content": ""}), C({"content": ""}, "stop")]))
    cases.append(("null-content-pieces", [C({"content": None, "reasoning_content": "r"}), C({"content": None}), C({}, "stop")]))
    cases.append(("tool-noncontiguous-out-of-order", [
        C({"tool_calls": [{"index": 3, "id": "b", "type": "function", "function": {"name": "two", "arguments": "{\"x\""}}]}),
        C({"tool_calls": [{"index": 1, "id": "a", "function": {"name": "one", "arguments": ""}}]}),
        C({"tool_calls": [{"index": 3, "function": {"arguments": ": 1}"}}, {"index": 1, "function": {"arguments": "{}"}}]}),
        C({}, "tool_calls")]))
    cases.append(("first-id-name-wins", [
        C({"tool_calls": [{"index": 0, "id": "first", "function": {"name": "keep", "arguments": "a"}}]}),
        C({"tool_calls": [{"index": 0, "id": "second", "type": "custom", "function": {"name": "drop", "arguments": "b"}}]})]))
    cases.append(("missing-id-type-name", [C({"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]})]))
    cases.append(("other-choice-ignored", [
        {"choices": [{"index": 1, "delta": {"role": "x", "content": "NO"}, "finish_reason": "length"},
                     {"index": 0, "delta": {"content": "yes"}, "finish_reason": None}]},
        {"choices": [{"index": 1, "delta": {"content": "NO"}, "finish_reason": "stop"}]}]))
    cases.append(("last-finish-and-usage", [C({"content": "a"}, "length"), C({}, None),
                                            {"choices": [], "usage": {"n": 1}}, {"choices": [], "usage": None},
                                            {"choices": [], "usage": {"n": 2}}, C({}, "stop")]))
    cases.append(("no-choices-key-content", [{"choices": []}, C({"role": None, "content": "x"})]))
    return cases


if __name__ == "__main__":
    rng = random.Random(7)
    for _ in range(3):
        s = random_stream(rng)
        print(json.dumps(assemble(s))[:300])
    for name, c in fixed_cases():
        print(name, json.dumps(assemble(c)))
