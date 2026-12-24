"""C4: Priority DAG Task Runner with Cancellation, Retries, and Deadlines (Node v24 native TS)."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from ..common import extract_code_block, run_cmd

PROMPT = """Implement a deterministic priority-scheduled asynchronous DAG task runner in **TypeScript** for **Node 24 native type-stripping** (standard library / Web APIs only — **erasable TypeScript syntax only**: NO `enum`, NO `namespace`, NO constructor parameter properties like `constructor(private x: number)`).

Provide one ```ts``` code block (`solution.ts`) exporting:

```ts
export interface TaskSpec<T = unknown> {
  id: string;
  deps: string[];
  priority: number; // higher runs first when multiple tasks are ready; tie-break by id asc
  timeoutMs?: number;
  retries?: number; // extra attempts after first failure or timeout (default 0)
  run: (ctx: { signal: AbortSignal; depResults: Record<string, unknown> }) => Promise<T> | T;
}

export interface RunOptions {
  concurrency: number;
  signal?: AbortSignal;
}

export interface RunReport {
  results: Record<string, unknown>;
  startOrder: string[];
  maxInFlight: number;
}

export async function runDAG(tasks: TaskSpec[], opts: RunOptions): Promise<RunReport>
```

Exact behavioral requirements:
1. **Validation (before starting any task):**
   - `concurrency` must be an integer `>= 1`; otherwise reject with `RangeError`.
   - Duplicate task `id` -> reject with `Error`.
   - Dependency `id` referencing an unknown task -> reject with `Error`.
   - Graph containing a cycle (including self-dependency) -> reject with `Error`.
   - Empty `tasks`: return `{ results: {}, startOrder: [], maxInFlight: 0 }` (unless `opts.signal?.aborted`, in which case reject with `opts.signal.reason ?? new Error("Aborted")`).
2. **Scheduling & priority:**
   - A task becomes ready only once **all** of its `deps` have succeeded.
   - Whenever capacity `< opts.concurrency` is available and >=1 task is ready, pick the ready task with the **highest `priority`**, breaking ties by **lexicographically smallest `id` (`a < b ? -1 : a > b ? 1 : 0`)**.
   - Record each task's `id` in `startOrder` on its **initial attempt** when it starts. Track `maxInFlight` accurately across concurrently running task attempts (never exceeding `opts.concurrency`).
3. **Isolation:** `depResults` passed to a task contains **only** the resolved values of its direct `deps` (not unrelated tasks).
4. **Retries & per-task timeout:**
   - If `timeoutMs` (`> 0`) expires before an attempt settles, abort that attempt's `ctx.signal` and treat that attempt as a failure.
   - Retry up to `retries ?? 0` extra times before declaring the task failed. Note: if failure is caused by external `opts.signal` abort or sibling DAG cancellation, do NOT retry.
5. **Fail-fast cancellation:**
   - If any task exhausts its retries (or `opts.signal` aborts), immediately trigger cancellation (`ctx.signal.abort(err)`) on all currently in-flight tasks, start no new tasks, wait for in-flight tasks to settle (with a bounded cleanup if a misbehaving task ignores signal, though well-behaved tasks listen to `signal`), and reject `runDAG` with that first failure error!

Output ONLY the ```ts``` block.
"""

REFERENCE = """export interface TaskSpec<T = unknown> {
  id: string;
  deps: string[];
  priority: number;
  timeoutMs?: number;
  retries?: number;
  run: (ctx: { signal: AbortSignal; depResults: Record<string, unknown> }) => Promise<T> | T;
}

export interface RunOptions {
  concurrency: number;
  signal?: AbortSignal;
}

export interface RunReport {
  results: Record<string, unknown>;
  startOrder: string[];
  maxInFlight: number;
}

function cmpIds(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

export async function runDAG(tasks: TaskSpec[], opts: RunOptions): Promise<RunReport> {
  if (!Number.isInteger(opts.concurrency) || opts.concurrency < 1) {
    throw new RangeError(`concurrency must be integer >= 1, got ${opts.concurrency}`);
  }
  if (opts.signal?.aborted) {
    throw opts.signal.reason ?? new Error("Aborted");
  }

  const byId = new Map<string, TaskSpec>();
  for (const t of tasks) {
    if (byId.has(t.id)) {
      throw new Error(`Duplicate task id: ${t.id}`);
    }
    byId.set(t.id, t);
  }

  const dependents = new Map<string, string[]>();
  const inDegree = new Map<string, number>();
  for (const t of tasks) {
    dependents.set(t.id, []);
    inDegree.set(t.id, t.deps.length);
  }
  for (const t of tasks) {
    for (const d of t.deps) {
      if (!byId.has(d)) {
        throw new Error(`Unknown dependency ${d} for task ${t.id}`);
      }
      dependents.get(d)!.push(t.id);
    }
  }

  // Kahn's cycle check
  const q: string[] = [];
  const degCopy = new Map(inDegree);
  for (const [id, deg] of degCopy.entries()) {
    if (deg === 0) q.push(id);
  }
  let visited = 0;
  while (q.length > 0) {
    const cur = q.pop()!;
    visited++;
    for (const nxt of dependents.get(cur)!) {
      const nd = degCopy.get(nxt)! - 1;
      degCopy.set(nxt, nd);
      if (nd === 0) q.push(nxt);
    }
  }
  if (visited !== tasks.length) {
    throw new Error("Cycle detected in task DAG");
  }

  if (tasks.length === 0) {
    return { results: {}, startOrder: [], maxInFlight: 0 };
  }

  const results: Record<string, unknown> = {};
  const startOrder: string[] = [];
  let maxInFlight = 0;
  let inFlight = 0;
  let completed = 0;
  let stopped = false;
  let firstErr: unknown = undefined;

  const ready: TaskSpec[] = [];
  for (const t of tasks) {
    if ((inDegree.get(t.id) ?? 0) === 0) {
      ready.push(t);
    }
  }
  const sortReady = () => {
    ready.sort((a, b) => {
      if (b.priority !== a.priority) return b.priority - a.priority;
      return cmpIds(a.id, b.id);
    });
  };
  sortReady();

  const dagAbort = new AbortController();
  const activeTaskPromises = new Set<Promise<void>>();

  return await new Promise<RunReport>((resolve, reject) => {
    const onExternalAbort = () => {
      const reason = opts.signal?.reason ?? new Error("Aborted");
      if (!stopped) {
        stopped = true;
        firstErr = reason;
        dagAbort.abort(reason);
      }
      Promise.allSettled([...activeTaskPromises]).then(() => reject(firstErr));
    };

    if (opts.signal) {
      opts.signal.addEventListener("abort", onExternalAbort, { once: true });
    }

    const cleanup = () => {
      if (opts.signal) {
        opts.signal.removeEventListener("abort", onExternalAbort);
      }
    };

    const failDag = (err: unknown) => {
      if (!stopped) {
        stopped = true;
        firstErr = err;
        dagAbort.abort(err);
      }
      Promise.allSettled([...activeTaskPromises]).then(() => {
        cleanup();
        reject(firstErr);
      });
    };

    const runWithAttempts = async (t: TaskSpec): Promise<unknown> => {
      const maxAttempts = 1 + Math.max(0, t.retries ?? 0);
      const depResults: Record<string, unknown> = {};
      for (const d of t.deps) {
        depResults[d] = results[d];
      }

      let lastErr: unknown;
      for (let attempt = 0; attempt < maxAttempts; attempt++) {
        if (stopped || dagAbort.signal.aborted) {
          throw firstErr ?? dagAbort.signal.reason ?? new Error("Aborted");
        }
        const ac = new AbortController();
        const onDagAbort = () => ac.abort(dagAbort.signal.reason ?? new Error("Aborted"));
        dagAbort.signal.addEventListener("abort", onDagAbort, { once: true });
        let timer: ReturnType<typeof setTimeout> | undefined;
        let timedOut = false;

        try {
          const execPromise = Promise.resolve().then(() => t.run({ signal: ac.signal, depResults }));
          if (t.timeoutMs !== undefined && t.timeoutMs > 0) {
            const timeoutPromise = new Promise<never>((_res, rej) => {
              timer = setTimeout(() => {
                timedOut = true;
                const err = new Error(`Task ${t.id} timed out after ${t.timeoutMs}ms`);
                ac.abort(err);
                rej(err);
              }, t.timeoutMs);
            });
            return await Promise.race([execPromise, timeoutPromise]);
          }
          return await execPromise;
        } catch (err) {
          lastErr = err;
          if (stopped || dagAbort.signal.aborted || (!timedOut && ac.signal.aborted)) {
            throw err;
          }
        } finally {
          if (timer !== undefined) clearTimeout(timer);
          dagAbort.signal.removeEventListener("abort", onDagAbort);
        }
      }
      throw lastErr;
    };

    const pump = () => {
      if (stopped) return;
      if (completed === tasks.length && inFlight === 0) {
        cleanup();
        resolve({ results, startOrder, maxInFlight });
        return;
      }

      sortReady();
      while (!stopped && inFlight < opts.concurrency && ready.length > 0) {
        const t = ready.shift()!;
        startOrder.push(t.id);
        inFlight++;
        if (inFlight > maxInFlight) maxInFlight = inFlight;

        const p = runWithAttempts(t)
          .then((val) => {
            inFlight--;
            if (stopped) return;
            results[t.id] = val;
            completed++;
            for (const depId of dependents.get(t.id)!) {
              const nd = inDegree.get(depId)! - 1;
              inDegree.set(depId, nd);
              if (nd === 0) {
                ready.push(byId.get(depId)!);
              }
            }
            pump();
          })
          .catch((err) => {
            inFlight--;
            if (!stopped) {
              failDag(err);
            }
          })
          .finally(() => {
            activeTaskPromises.delete(p);
          });

        activeTaskPromises.add(p);
      }
    };

    pump();
  });
}
"""

BROKEN_BASELINE = """export interface TaskSpec<T = unknown> {
  id: string;
  deps: string[];
  priority: number;
  timeoutMs?: number;
  retries?: number;
  run: (ctx: { signal: AbortSignal; depResults: Record<string, unknown> }) => Promise<T> | T;
}
export interface RunOptions { concurrency: number; signal?: AbortSignal; }
export interface RunReport { results: Record<string, unknown>; startOrder: string[]; maxInFlight: number; }

export async function runDAG(tasks: TaskSpec[], opts: RunOptions): Promise<RunReport> {
  // BUG: no cycle check, no priority, ignores concurrency, ignores timeout/retries/cancel
  const results: Record<string, unknown> = {};
  const startOrder: string[] = [];
  const ac = new AbortController();
  for (const t of tasks) {
    startOrder.push(t.id);
    results[t.id] = await t.run({ signal: ac.signal, depResults: results });
  }
  return { results, startOrder, maxInFlight: 1 };
}
"""

HIDDEN_TEST_TS = r"""
import assert from "node:assert/strict";
import { runDAG } from "./solution.ts";
import type { TaskSpec } from "./solution.ts";

function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

async function main() {
  const outcomes: { name: string; pass: boolean; msg?: string }[] = [];
  async function check(name: string, fn: () => Promise<void>) {
    try {
      await fn();
      outcomes.push({ name, pass: true });
    } catch (e: unknown) {
      outcomes.push({ name, pass: false, msg: e instanceof Error ? e.message : String(e) });
    }
  }

  await check("validation_errors", async () => {
    await assert.rejects(() => runDAG([], { concurrency: 0 }), RangeError);
    await assert.rejects(() => runDAG([], { concurrency: 1.5 }), RangeError);
    await assert.rejects(
      () =>
        runDAG(
          [
            { id: "a", deps: [], priority: 1, run: () => 1 },
            { id: "a", deps: [], priority: 1, run: () => 2 },
          ],
          { concurrency: 1 }
        ),
      Error
    );
    await assert.rejects(
      () => runDAG([{ id: "a", deps: ["missing"], priority: 1, run: () => 1 }], { concurrency: 1 }),
      Error
    );
    await assert.rejects(
      () =>
        runDAG(
          [
            { id: "a", deps: ["b"], priority: 1, run: () => 1 },
            { id: "b", deps: ["a"], priority: 1, run: () => 2 },
          ],
          { concurrency: 2 }
        ),
      Error
    );
  });

  await check("priority_tiebreak_and_dep_isolation", async () => {
    const seenDeps: Record<string, string[]> = {};
    const rep = await runDAG(
      [
        { id: "b", deps: [], priority: 5, run: () => "B" },
        { id: "a", deps: [], priority: 5, run: () => "A" },
        { id: "top", deps: [], priority: 10, run: () => "TOP" },
        {
          id: "join",
          deps: ["a", "b"],
          priority: 100,
          run: ({ depResults }) => {
            seenDeps["join"] = Object.keys(depResults).sort();
            return `${depResults["a"]}+${depResults["b"]}`;
          },
        },
      ],
      { concurrency: 1 }
    );
    assert.deepEqual(rep.startOrder, ["top", "a", "b", "join"]);
    assert.equal(rep.maxInFlight, 1);
    assert.deepEqual(seenDeps["join"], ["a", "b"]);
    assert.equal(rep.results["join"], "A+B");
  });

  await check("retries_and_per_task_timeout", async () => {
    let attempts = 0;
    const rep = await runDAG(
      [
        {
          id: "flaky",
          deps: [],
          priority: 1,
          timeoutMs: 30,
          retries: 2,
          run: async ({ signal }) => {
            attempts++;
            if (attempts === 1) {
              await new Promise((r) => setTimeout(r, 120)); // trigger timeout
              assert.equal(signal.aborted, true);
              return "late";
            }
            if (attempts === 2) {
              throw new Error("transient");
            }
            return "ok-3";
          },
        },
      ],
      { concurrency: 2 }
    );
    assert.equal(attempts, 3);
    assert.equal(rep.results["flaky"], "ok-3");
  });

  await check("fail_fast_aborts_in_flight_and_external_abort", async () => {
    let victimAborted = false;
    let startedSkipped = false;
    await assert.rejects(
      () =>
        runDAG(
          [
            {
              id: "boom",
              deps: [],
              priority: 10,
              run: async () => {
                await new Promise((r) => setTimeout(r, 15));
                throw new Error("fatal-boom");
              },
            },
            {
              id: "victim",
              deps: [],
              priority: 5,
              run: ({ signal }) =>
                new Promise((resolve) => {
                  signal.addEventListener("abort", () => {
                    victimAborted = true;
                    resolve("aborted");
                  });
                }),
            },
            {
              id: "downstream",
              deps: ["boom"],
              priority: 99,
              run: () => {
                startedSkipped = true;
                return 1;
              },
            },
          ],
          { concurrency: 2 }
        ),
      /fatal-boom/
    );
    assert.equal(victimAborted, true);
    assert.equal(startedSkipped, false);

    const ext = new AbortController();
    setTimeout(() => ext.abort(new Error("ext-stop")), 15);
    await assert.rejects(
      () =>
        runDAG(
          [
            {
              id: "wait",
              deps: [],
              priority: 1,
              run: ({ signal }) =>
                new Promise((_res, rej) => {
                  signal.addEventListener("abort", () => rej(signal.reason));
                }),
            },
          ],
          { concurrency: 1, signal: ext.signal }
        ),
      /ext-stop/
    );
  });

  await check("randomized_100_dags_concurrency_and_topo", async () => {
    const rand = rng(424242);
    for (let g = 0; g < 100; g++) {
      const n = 4 + Math.floor(rand() * 9);
      const conc = 1 + Math.floor(rand() * 4);
      const finished = new Set<string>();
      const specs: TaskSpec[] = [];
      for (let i = 0; i < n; i++) {
        const deps: string[] = [];
        for (let j = 0; j < i; j++) {
          if (rand() < 0.35) deps.push(`t${j}`);
        }
        const prio = Math.floor(rand() * 6);
        specs.push({
          id: `t${i}`,
          deps,
          priority: prio,
          run: async ({ depResults }) => {
            for (const d of deps) {
              assert.equal(finished.has(d), true, `dep ${d} not finished before t${i}`);
              assert.ok(d in depResults);
            }
            assert.equal(Object.keys(depResults).length, deps.length);
            if (rand() < 0.5) await new Promise((r) => setTimeout(r, 1));
            finished.add(`t${i}`);
            return i * 10;
          },
        });
      }
      const rep = await runDAG(specs, { concurrency: conc });
      assert.equal(rep.startOrder.length, n);
      assert.ok(rep.maxInFlight <= conc && rep.maxInFlight >= 1);
      for (let i = 0; i < n; i++) assert.equal(rep.results[`t${i}`], i * 10);
    }
  });

  console.log("__TS_RES__" + JSON.stringify(outcomes));
  if (outcomes.some((o) => !o.pass)) process.exitCode = 1;
}
main();
"""


def grade(response_text: str) -> dict[str, Any]:
    code = extract_code_block(response_text, ("ts", "typescript"))
    if not code:
        return {"score": 0.0, "passed": 0, "total": 5, "details": ["no ```ts``` block found"]}
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / "solution.ts").write_text(code, encoding="utf-8")
        (p / "test_hidden.ts").write_text(HIDDEN_TEST_TS, encoding="utf-8")
        rc, out, err, elapsed, timed_out = run_cmd(["node", "test_hidden.ts"], p, timeout=30.0)
    if timed_out:
        return {"score": 0.0, "passed": 0, "total": 5, "details": ["node test timed out"]}
    for ln in reversed(out.splitlines()):
        if ln.startswith("__TS_RES__"):
            outcomes = json.loads(ln[len("__TS_RES__") :])
            passed = sum(1 for o in outcomes if o["pass"])
            total = max(1, len(outcomes))
            details = [f"{o['name']}: {o.get('msg', 'failed')}" for o in outcomes if not o["pass"]]
            return {"score": round(10.0 * passed / total, 2), "passed": passed, "total": total, "details": details}
    return {
        "score": 0.0,
        "passed": 0,
        "total": 5,
        "details": [(out + "\n" + err).strip()[-400:]],
    }


TASK = {
    "id": "c4_ts_scheduler",
    "track": "C",
    "title": "Priority DAG Async Runner (TypeScript)",
    "language": "typescript",
    "prompt": PROMPT,
    "reference": f"```ts\n{REFERENCE}\n```",
    "broken_baseline": f"```ts\n{BROKEN_BASELINE}\n```",
    "grade": grade,
}
