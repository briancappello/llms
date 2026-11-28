// node test_maplimit.mjs MODULE.ts -> prints JSON {ok, n, fails}
const mod = await import(process.argv[2]);
const mapLimit = mod.mapLimit ?? mod.default;
const flush = () => new Promise((r) => setImmediate(r));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
function deferred() { let res, rej; const p = new Promise((a, b) => { res = a; rej = b; }); return { p, res, rej }; }
async function settle(p, ms = 2000) {
  return Promise.race([p.then((v) => ({ v }), (e) => ({ e })), sleep(ms).then(() => ({ timeout: true }))]);
}
let ok = 0, n = 0; const fails = [];
async function check(name, f) {
  n++;
  try { if (await f()) ok++; else fails.push(name); }
  catch (e) { fails.push(`${name}: threw ${e && e.message}`); }
}

await check("empty", async () => {
  let calls = 0; const r = await settle(Promise.resolve().then(() => mapLimit([], 2, async () => { calls++; })));
  return Array.isArray(r.v) && r.v.length === 0 && calls === 0;
});
await check("order", async () => {
  const xs = [...Array(20).keys()];
  const r = await settle(mapLimit(xs, 3, async (x) => { await sleep((x * 7) % 5); return x * 2; }));
  return JSON.stringify(r.v) === JSON.stringify(xs.map((x) => x * 2));
});
await check("index-arg", async () => {
  const r = await settle(mapLimit(["a", "b", "c"], 2, async (x, i) => `${x}${i}`));
  return JSON.stringify(r.v) === '["a0","b1","c2"]';
});
await check("max-in-flight-equals-limit", async () => {
  let cur = 0, max = 0;
  await mapLimit([...Array(12).keys()], 3, async () => { cur++; max = Math.max(max, cur); await sleep(2); cur--; });
  return max === 3;
});
await check("limit-above-n", async () => {
  let cur = 0, max = 0;
  const r = await settle(mapLimit([1, 2, 3], 10, async (x) => { cur++; max = Math.max(max, cur); await sleep(1); cur--; return x; }));
  return max === 3 && JSON.stringify(r.v) === "[1,2,3]";
});
await check("pool-not-batches", async () => {
  const ds = [0, 1, 2, 3].map(() => deferred()); const started = [];
  const p = mapLimit([0, 1, 2, 3], 2, (i) => { started.push(i); return ds[i].p; });
  await flush();
  const s0 = started.join();
  ds[1].res("b"); await flush(); await flush();
  const s1 = started.join();             // 2 must start while 0 is still pending
  ds[2].res("c"); await flush(); await flush();
  const s2 = started.join();
  ds[0].res("a"); ds[3].res("d");
  const r = await settle(p);
  return s0 === "0,1" && s1 === "0,1,2" && s2 === "0,1,2,3" && JSON.stringify(r.v) === '["a","b","c","d"]';
});
await check("reject-same-error-and-stop", async () => {
  const ds = [...Array(10).keys()].map(() => deferred()); const started = [];
  const p = mapLimit([...Array(10).keys()], 2, (i) => { started.push(i); return ds[i].p; });
  const out = settle(p, 500);
  await flush(); ds[0].res(0); await flush(); await flush(); ds[1].res(1); await flush(); await flush();
  // running: 2, 3
  const err = new Error("boom");
  ds[3].rej(err); await flush(); await flush();
  const after = started.length;
  ds[2].res(2); await flush(); await flush();
  const r = await out;
  return r.e === err && after === 4 && started.length === 4;
});
await check("sync-throw-is-rejection", async () => {
  const err = new Error("sync");
  const r = await settle(Promise.resolve().then(() => mapLimit([1, 2, 3], 2, (x) => { if (x === 2) throw err; return Promise.resolve(x); })));
  return r.e === err;
});
for (const bad of [0, -1, 1.5, NaN]) {
  await check(`bad-limit-${bad}`, async () => {
    let calls = 0;
    const r = await settle(Promise.resolve().then(() => mapLimit([1, 2], bad, async (x) => { calls++; return x; })), 300);
    return r.e instanceof RangeError && calls === 0;
  });
}
await check("random-300", async () => {
  let seed = 12345; const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
  for (let run = 0; run < 300; run++) {
    const len = Math.floor(rnd() * 25), limit = 1 + Math.floor(rnd() * 6);
    const failAt = rnd() < 0.3 && len > 0 ? Math.floor(rnd() * len) : -1;
    const delays = [...Array(len)].map(() => Math.floor(rnd() * 3));
    let cur = 0, max = 0, rejectedAt = null; const calls = new Array(len).fill(0); const startTimes = [];
    const p = mapLimit([...Array(len).keys()], limit, async (i) => {
      calls[i]++; startTimes.push([i, performance.now()]); cur++; max = Math.max(max, cur);
      await sleep(delays[i]); cur--;
      if (i === failAt) { throw Object.assign(new Error("f"), { idx: i }); }
      return i * 3;
    });
    const r = await settle(p.catch((e) => { rejectedAt = performance.now(); throw e; }), 3000);
    if (r.timeout || max > limit || calls.some((c) => c > 1)) return false;
    if (failAt < 0) {
      if (!r.v || JSON.stringify(r.v) !== JSON.stringify([...Array(len).keys()].map((i) => i * 3))) return false;
      if (calls.some((c) => c !== 1)) return false;
    } else {
      if (!r.e || r.e.idx !== failAt) return false;
      await sleep(8);
      if (startTimes.some(([, t]) => t > rejectedAt + 0.5)) return false;
    }
  }
  return true;
});
console.log(JSON.stringify({ ok, n, fails }));
