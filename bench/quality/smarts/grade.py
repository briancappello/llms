#!/usr/bin/env python3
"""Run the code-task replies (p1-duration, p3-lru) of each model against fixed tests.

    grade.py RESULTS_DIR MODEL [MODEL ...]     (RESULTS_DIR holds run.py's MODEL.json files)

Executes model-written code in this process: only run it on replies from models you serve yourself.
"""
import json, os, re, sys, traceback

def code_of(reply):
    m = re.findall(r"```(?:python|py)?\n(.*?)```", reply or "", re.S)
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

DIR = sys.argv[1]
for model in sys.argv[2:]:
    d = json.load(open(os.path.join(DIR, f"{model}.json")))
    for pid, fn, name in (("p1-duration", t_duration, "parse_duration"), ("p3-lru", t_lru, "LRUCache")):
        code = code_of(d.get(pid, {}).get("content"))
        if not code:
            print(f"{model:20s} {pid:12s} no code block"); continue
        ns = {}
        try:
            exec(code, ns)
            ok, n, fails = fn(ns)
        except Exception as e:
            ok, n, fails = 0, 1, [f"exec failed: {e!r}"]
        print(f"{model:20s} {pid:12s} {ok}/{n}  {'; '.join(fails)[:300]}")
