#!/usr/bin/env python3
"""Run the mechanically checkable replies of each model against fixed tests.

    grade.py RESULTS_DIR MODEL [MODEL ...]     (RESULTS_DIR holds run.py's MODEL.json files)

Set v1 (and the first 8 prompts of v2): p1-duration (20 checks), p3-lru (9). Set v2 adds p9-diffedit
(the reply's diff applied to retry.py: strict git apply, else --recount or lenient patch with a
format note; then 16 checks), p10-sql (column names + 400 random
databases against a reference), p11-ts-pool (13 checks under node, incl. 300 random runs), p13-stream-spec
(10 fixed streams + no-mutation + 2000 random streams against a reference), and the numbers of the two
single-answer prompts p14-perf and p15-kv-math. The set comes from each file's "_meta" (absent = v1).

Executes model-written code (Python in this process, TypeScript under node): only run it on replies
from models you serve yourself.
"""
import json, os, random, re, subprocess, sys, tempfile, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "v2"))

def code_of(reply, langs="python|py"):
    m = re.findall(r"```(?:" + langs + r")?[ \t]*\n(.*?)```", reply or "", re.S)
    return m[-1] if m else None

DUR_OK = {"1h30m": 5400, "45s": 45, "2d4h": 187200, "1h 2m 3s": 3723, "90m": 5400, "0s": 0,
          "1d": 86400, "10h5s": 36005}
DUR_BAD = ["", "5", "1x", "1h1h", "30m1h", "h", "-5s", "1h  2m", " 1h", "1H", "1.5h", "m30"]

def t_duration(ns):
    f = ns["parse_duration"]; ok = 0; fails = []
    for s, v in DUR_OK.items():
        try:
            r = f(s); ok += r == v
            if r != v: fails.append(f"{s!r}->{r}")
        except Exception as e:
            fails.append(f"{s!r} raised {type(e).__name__}")
    for s in DUR_BAD:
        try:
            r = f(s); fails.append(f"{s!r} accepted ->{r}")
        except ValueError:
            ok += 1
        except Exception as e:
            fails.append(f"{s!r} raised {type(e).__name__}")
    return ok, len(DUR_OK) + len(DUR_BAD), fails

def t_lru(ns):
    C = ns["LRUCache"]; ok = 0; n = 0; fails = []
    def check(name, cond):
        nonlocal ok, n
        n += 1; ok += bool(cond)
        if not cond: fails.append(name)
    try:
        c = C(2); c.put(1, 1); c.put(2, 2); check("get1", c.get(1) == 1); c.put(3, 3)
        check("evict2", c.get(2) == -1); c.put(4, 4); check("evict1", c.get(1) == -1)
        check("get3", c.get(3) == 3); check("get4", c.get(4) == 4)
        c = C(2); c.put(1, 1); c.put(2, 2); c.put(1, 10); c.put(3, 3)
        check("update-recency", c.get(1) == 10 and c.get(2) == -1)
        c = C(0); c.put(1, 1); check("cap0", c.get(1) == -1)
        c = C(1); c.put(1, 1); c.put(2, 2); check("cap1", c.get(1) == -1 and c.get(2) == 2)
        import random
        random.seed(0); c = C(50); ref = {}; order = []
        good = True
        for _ in range(20000):
            k = random.randrange(120)
            if random.random() < 0.5:
                v = random.randrange(1000); c.put(k, v)
                if k in ref: order.remove(k)
                ref[k] = v; order.append(k)
                if len(order) > 50: del ref[order.pop(0)]
            else:
                exp = ref.get(k, -1)
                if k in ref: order.remove(k); order.append(k)
                if c.get(k) != exp: good = False
        check("random-20000", good)
    except Exception:
        fails.append("crash: " + traceback.format_exc(limit=1).splitlines()[-1])
    return ok, max(n, 9), fails

# ---- set v2 ----------------------------------------------------------------------------------

def v2_prompt(pid):
    d = json.load(open(os.path.join(HERE, "prompts-v2.json")))
    return next(p["prompt"] for p in d["prompts"] if p["id"] == pid)


def apply_diff(reply):
    """retry.py patched by the reply's diff -> (module source, how) or (None, why)."""
    diff = code_of(reply, "diff|patch|udiff")
    if not diff:
        return None, "no diff block"
    orig = re.search(r"```python\n(.*?)```", v2_prompt("p9-diffedit"), re.S).group(1)
    # Strict first: GNU patch accepts a hunk whose header undercounts its lines and silently drops
    # the lines past the count (seen 2026-11-28), so it is only the last resort.
    tries = [(["git", "apply", "p.diff"], "git apply (strict)"),
             (["git", "apply", "--recount", "p.diff"], "only git apply --recount (bad hunk counts)"),
             (["patch", "-p1", "--batch", "--forward", "-s", "-i", "p.diff"],
              "only lenient GNU patch (malformed hunks; parts may be dropped)")]
    errs = []
    with tempfile.TemporaryDirectory() as t:
        subprocess.run(["git", "init", "-q"], cwd=t)
        open(os.path.join(t, "p.diff"), "w").write(diff if diff.endswith("\n") else diff + "\n")
        for cmd, how in tries:
            open(os.path.join(t, "retry.py"), "w").write(orig)
            r = subprocess.run(cmd, cwd=t, capture_output=True, text=True)
            if r.returncode == 0:
                return open(os.path.join(t, "retry.py")).read(), how
            errs.append((r.stdout + r.stderr).strip().splitlines()[:1])
        return None, "diff does not apply: " + str(errs)[:200]


def t_retry(ns):
    B, retry, RetryError = ns["Backoff"], ns["retry"], ns["RetryError"]
    ok = 0; n = 0; fails = []
    def check(name, f):
        nonlocal ok, n
        n += 1
        try:
            r = f()
        except Exception as e:
            r = False; name += f" ({type(e).__name__}: {e})"[:80]
        ok += bool(r)
        if not r: fails.append(name)
    check("delay1=base", lambda: B(base=0.5, factor=3).delay(1) == 0.5)
    check("delay3", lambda: B(base=0.5, factor=3).delay(3) == 4.5)
    check("cap", lambda: B(base=1, factor=10, max_delay=50).delay(3) == 50)
    check("overflow-float", lambda: B().delay(5000) == 10.0)
    check("overflow-int-factor", lambda: B(base=0.5, factor=2, max_delay=7).delay(100000) == 7)
    check("base0-huge-n", lambda: B(base=0, factor=2.0).delay(5000) == 0)
    def jit():
        b = B(base=1, factor=2, max_delay=100, jitter=0.5, rng=random.Random(1))
        v = [b.delay(3) for _ in range(300)]
        w = [B(max_delay=8, jitter=0.25, rng=random.Random(2)).delay(4000) for _ in range(50)]
        return all(2 <= x <= 6 for x in v) and len(set(v)) > 100 and all(6 <= x <= 10 for x in w)
    check("jitter-range", jit)
    def run(attempts, outcomes, retry_on=(Exception,), backoff=None, on_retry=None):
        sleeps, calls = [], []
        kw = {"attempts": attempts, "retry_on": retry_on, "sleep": sleeps.append,
              "backoff": backoff or B(base=0.5, factor=3)}
        if on_retry is not None:
            kw["on_retry"] = on_retry
        @retry(**kw)
        def f(x, y=0):
            calls.append((x, y)); o = outcomes[len(calls) - 1]
            if isinstance(o, BaseException): raise o
            return o
        try:
            res = ("ok", f(1, y=2))
        except BaseException as e:
            res = ("exc", e)
        return res, sleeps, calls
    def third_ok():
        res, sl, calls = run(3, [ValueError("a"), ValueError("b"), 42])
        return res == ("ok", 42) and sl == [0.5, 1.5] and calls == [(1, 2)] * 3
    check("success-on-3rd", third_ok)
    def all_fail():
        es = [ValueError("a"), ValueError("b"), ValueError("c")]
        (kind, e), sl, calls = run(3, es)
        return (kind == "exc" and isinstance(e, RetryError) and e.attempts == 3 and e.last is es[2]
                and e.__cause__ is es[2] and sl == [0.5, 1.5] and len(calls) == 3)
    check("all-fail-no-final-sleep", all_fail)
    def nonretry():
        err = TypeError("t")
        (kind, e), sl, calls = run(3, [err], retry_on=(KeyError,))
        return kind == "exc" and e is err and sl == [] and len(calls) == 1
    check("non-retryable-propagates", nonretry)
    def one_attempt():
        (kind, e), sl, calls = run(1, [ValueError("x")])
        return kind == "exc" and isinstance(e, RetryError) and sl == [] and len(calls) == 1
    check("attempts-1", one_attempt)
    def cb():
        es = [ValueError("a"), ValueError("b"), ValueError("c")]; seen = []
        b = B(base=1, factor=2, jitter=0.5, rng=random.Random(3))
        res, sl, calls = run(3, es, backoff=b, on_retry=lambda a, e, d: seen.append((a, e, d)))
        return [(a, e) for a, e, _ in seen] == [(1, es[0]), (2, es[1])] and [d for *_, d in seen] == sl and len(sl) == 2
    check("on_retry-args-and-same-delay", cb)
    def cb2():
        seen = []
        res, sl, calls = run(3, [ValueError("a"), 7], on_retry=lambda *a: seen.append(a))
        res2, _, _ = run(3, [5], on_retry=lambda *a: seen.append(a))
        return res == ("ok", 7) and len(seen) == 1 and res2 == ("ok", 5)
    check("on_retry-count", cb2)
    def wraps():
        @retry(sleep=lambda s: None)
        def named(): return 1
        return named.__name__ == "named" and named() == 1
    check("wraps", wraps)
    def zero():
        try:
            retry(attempts=0)
        except ValueError:
            return True
        return False
    check("attempts-0-ValueError", zero)
    def n0():
        try:
            B().delay(0)
        except ValueError:
            return True
        return False
    check("delay0-ValueError", n0)
    return ok, n, fails


def t_sql(query):
    import sqlite3
    from sql_ref import make_db
    fails = []; ok = 0
    db, _ = make_db(0)
    try:
        cur = db.execute(query)
        cols = [c[0] for c in cur.description]
    except Exception as e:
        return 0, 2, [f"query fails: {e}"]
    if cols == ["country", "customer_name", "revenue_cents"]:
        ok += 1
    else:
        fails.append(f"columns {cols}")
    bad = 0; first = None
    for seed in range(400):
        db, exp = make_db(seed)
        try:
            got = [tuple(r) for r in db.execute(query)]
        except Exception as e:
            got = repr(e)
        if got != exp:
            bad += 1
            first = first or f"seed {seed}: got {str(got)[:120]} want {str(exp)[:120]}"
    if bad == 0:
        ok += 1
    else:
        fails.append(f"random dbs: {bad}/400 wrong; {first}")
    return ok, 2, fails


def t_ts(code):
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "sol.ts")
        open(p, "w").write(code)
        r = subprocess.run(["node", os.path.join(HERE, "v2", "test_maplimit.mjs"), p], capture_output=True,
                           text=True, timeout=120)
        try:
            d = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:
            return 0, 13, ["node failed: " + (r.stderr.strip().splitlines() or ["?"])[-1][:200]]
        return d["ok"], d["n"], d["fails"]


def t_stream(ns):
    import copy
    from stream_ref import assemble as ref, fixed_cases, random_stream
    f = ns["assemble"]; ok = 0; n = 0; fails = []
    for name, chunks in fixed_cases():
        n += 1
        try:
            got = f(copy.deepcopy(chunks))
            if got == ref(chunks): ok += 1
            else: fails.append(f"{name}: {json.dumps(got)[:140]}")
        except Exception as e:
            fails.append(f"{name}: {type(e).__name__} {e}"[:120])
    n += 1
    rng = random.Random(11); chunks = random_stream(rng); before = copy.deepcopy(chunks)
    try:
        f(chunks); ok += chunks == before
        if chunks != before: fails.append("mutates input")
    except Exception as e:
        fails.append(f"mutation check: {e!r}"[:100])
    n += 1
    rng = random.Random(5); bad = 0; first = None
    for _ in range(2000):
        chunks = random_stream(rng)
        try:
            got = f(copy.deepcopy(chunks))
        except Exception as e:
            got = repr(e)
        if got != ref(chunks):
            bad += 1; first = first or json.dumps(got)[:140]
    ok += bad == 0
    if bad: fails.append(f"random: {bad}/2000 wrong; first {first}")
    return ok, n, fails


def numbers_in(text):
    # LaTeX and typographic thousands separators: 33{,}024, 33\,024, 33 024 (thin/narrow spaces)
    text = re.sub(r"\{,\}|\\,|[\u2009\u202f\u00a0]", ",", text or "")
    text = re.sub(r"(?<=\d) (?=\d{3}\b)", ",", text)  # "10 000", "2 504 500"
    return {re.sub(r"[,_\s]", "", m) for m in re.findall(r"\d[\d,_]*(?:\.\d+)?", text or "")}


def t_numbers(reply, want):
    """Each expected value (alternatives split by |) must appear in the reply's final answer (content)."""
    have = numbers_in(reply); fails = [w for w in want if not set(w.split("|")) & have]
    return len(want) - len(fails), len(want), [f"missing {w}" for w in fails]


V2_NUMBERS = {"p14-perf": ["2504500", "10000"],
              "p15-kv-math": ["33024", "314576", "0.60|0.6", "70464307200", "65.625|65.63|65.62"]}


def grade_v2(model, d):
    for pid in ("p9-diffedit", "p10-sql", "p11-ts-pool", "p13-stream-spec", "p14-perf", "p15-kv-math"):
        reply = d.get(pid, {}).get("content")
        note = ""
        try:
            if pid == "p9-diffedit":
                src, how = apply_diff(reply)
                if src is None:
                    print(f"{model:20s} {pid:16s} 0/16  {how}"); continue
                note = f"[applied by {how}] "
                ns = {"__name__": "retry"}; exec(src, ns); ok, n, fails = t_retry(ns)
            elif pid == "p10-sql":
                q = code_of(reply, "sql|sqlite")
                ok, n, fails = t_sql(q) if q else (0, 2, ["no sql block"])
            elif pid == "p11-ts-pool":
                c = code_of(reply, "ts|typescript")
                ok, n, fails = t_ts(c) if c else (0, 13, ["no ts block"])
            elif pid == "p13-stream-spec":
                c = code_of(reply)
                if not c:
                    print(f"{model:20s} {pid:16s} no code block"); continue
                ns = {}; exec(c, ns); ok, n, fails = t_stream(ns)
            else:
                ok, n, fails = t_numbers(reply, V2_NUMBERS[pid])
        except Exception as e:
            ok, n, fails = 0, 1, [f"failed: {e!r}"[:200]]
        print(f"{model:20s} {pid:16s} {ok}/{n}  {note}{'; '.join(fails)[:400]}")


DIR = sys.argv[1]
for model in sys.argv[2:]:
    d = json.load(open(os.path.join(DIR, f"{model}.json")))
    pset = d.get("_meta", {}).get("set", "v1")
    for pid, fn, name in (("p1-duration", t_duration, "parse_duration"), ("p3-lru", t_lru, "LRUCache")):
        code = code_of(d.get(pid, {}).get("content"))
        if not code:
            print(f"{model:20s} {pid:16s} no code block"); continue
        ns = {}
        try:
            exec(code, ns)
            ok, n, fails = fn(ns)
        except Exception as e:
            ok, n, fails = 0, 1, [f"exec failed: {e!r}"]
        print(f"{model:20s} {pid:16s} {ok}/{n}  {'; '.join(fails)[:300]}")
    if pset == "v2":
        grade_v2(model, d)
