"""C3: Bounded Single-Flight Cache with Smart Cancellation (Go 1.27 + go test -race)."""
from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any

from ..common import extract_code_block, run_cmd

PROMPT = """Implement package `sfcache` in **Go 1.22+** (standard library only): a concurrency-safe, bounded single-flight cache with cooperative cancellation.

Provide one ```go``` code block containing `package sfcache` with this exact exported API:

```go
package sfcache

import "context"

type FetchFunc func(ctx context.Context, key string) ([]byte, error)

type Stats struct {
	Hits                int64
	Misses              int64
	InFlight            int64
	MaxObservedInFlight int64
}

type Cache struct { /* unexported */ }

func New(maxInFlight int, fetch FetchFunc) *Cache
func (c *Cache) Get(ctx context.Context, key string) ([]byte, error)
func (c *Cache) Invalidate(key string)
func (c *Cache) Stats() Stats
```

Exact behavioral requirements:
1. **Cached hits:** Once `key` has been fetched cleanly (and not invalidated while in flight), later `Get` calls return a copy (or safe slice) of the cached bytes without calling `fetch`, and increment `Stats.Hits`.
2. **Single-flight deduplication:** Concurrent `Get` calls for the same uncached `key` share **one** active `fetch` call (`Stats.Misses` increments once per initiated fetch, not per waiter).
3. **Bounded concurrency (`maxInFlight`):** If `maxInFlight <= 0`, treat it as `1`. Across distinct keys, the number of concurrently executing `fetch` calls (`Stats.InFlight`, tracked as `MaxObservedInFlight`) MUST NEVER exceed `maxInFlight`.
   - **Important deadlock rule:** Do NOT hold the map mutex while waiting for a `maxInFlight` semaphore slot or while calling `fetch`! Waiting on the semaphore MUST respect the caller's `ctx` if no slot has been acquired yet.
4. **Cooperative partial vs total cancellation:**
   - The underlying `fetch` runs with a child `context.Context` derived from `context.Background()` + `context.WithCancel`.
   - If waiter A's `ctx` cancels while waiter B is still waiting on the same key, waiter A returns `ctx.Err()`, **but `fetch` continues running for waiter B**!
   - If **all** active waiters on an in-flight key have canceled (active waiter count drops to 0), cancel the underlying `fetch` context promptly so the upstream call aborts and frees its semaphore slot.
5. **Errors & panics:** Never cache errors (or canceled fetches). If `fetch` panics, recover it safely, release the semaphore slot & in-flight entry, and return a non-nil error to waiting callers (no deadlocks).
6. **Invalidate safety:** If `Invalidate(key)` is called while a fetch for `key` is already in flight, mark that in-flight generation so when it completes it still returns its result/error to its current waiters **without** writing stale bytes into the cache (and future `Get` calls start a fresh fetch). Calling `Invalidate(key)` on an idle cached key removes it.
7. Must pass `go test -race` cleanly with zero data races!

Output ONLY the ```go``` code block.
"""

REFERENCE = """package sfcache

import (
	"context"
	"fmt"
	"sync"
)

type FetchFunc func(ctx context.Context, key string) ([]byte, error)

type Stats struct {
	Hits                int64
	Misses              int64
	InFlight            int64
	MaxObservedInFlight int64
}

type call struct {
	done    chan struct{}
	waiters int
	cancel  context.CancelFunc
	stale   bool
	val     []byte
	err     error
}

type Cache struct {
	mu          sync.Mutex
	sem         chan struct{}
	fetch       FetchFunc
	entries     map[string][]byte
	inflight    map[string]*call
	hits        int64
	misses      int64
	curInFlight int64
	maxInFlight int64
}

func New(maxInFlight int, fetch FetchFunc) *Cache {
	if maxInFlight <= 0 {
		maxInFlight = 1
	}
	return &Cache{
		sem:      make(chan struct{}, maxInFlight),
		fetch:    fetch,
		entries:  make(map[string][]byte),
		inflight: make(map[string]*call),
	}
}

func (c *Cache) Stats() Stats {
	c.mu.Lock()
	defer c.mu.Unlock()
	return Stats{
		Hits:                c.hits,
		Misses:              c.misses,
		InFlight:            c.curInFlight,
		MaxObservedInFlight: c.maxInFlight,
	}
}

func (c *Cache) Invalidate(key string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	delete(c.entries, key)
	if cl, ok := c.inflight[key]; ok {
		cl.stale = true
		delete(c.inflight, key)
	}
}

func (c *Cache) Get(ctx context.Context, key string) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	c.mu.Lock()
	if v, ok := c.entries[key]; ok {
		c.hits++
		out := append([]byte(nil), v...)
		c.mu.Unlock()
		return out, nil
	}

	if cl, ok := c.inflight[key]; ok {
		cl.waiters++
		c.mu.Unlock()
		return c.waitCall(ctx, key, cl)
	}

	fetchCtx, cancel := context.WithCancel(context.Background())
	cl := &call{
		done:    make(chan struct{}),
		waiters: 1,
		cancel:  cancel,
	}
	c.misses++
	c.inflight[key] = cl
	c.mu.Unlock()

	go c.runCall(fetchCtx, key, cl)
	return c.waitCall(ctx, key, cl)
}

func (c *Cache) waitCall(ctx context.Context, key string, cl *call) ([]byte, error) {
	select {
	case <-cl.done:
		c.mu.Lock()
		cl.waiters--
		c.mu.Unlock()
		if cl.err != nil {
			return nil, cl.err
		}
		return append([]byte(nil), cl.val...), nil
	case <-ctx.Done():
		c.mu.Lock()
		cl.waiters--
		if cl.waiters == 0 {
			cl.cancel()
		}
		c.mu.Unlock()
		return nil, ctx.Err()
	}
}

func (c *Cache) runCall(fetchCtx context.Context, key string, cl *call) {
	var acquired bool
	defer func() {
		if r := recover(); r != nil {
			cl.err = fmt.Errorf("fetch panic: %v", r)
		}
		c.mu.Lock()
		if acquired {
			c.curInFlight--
			<-c.sem
		}
		if cur, ok := c.inflight[key]; ok && cur == cl {
			delete(c.inflight, key)
		}
		if cl.err == nil && !cl.stale {
			c.entries[key] = append([]byte(nil), cl.val...)
		}
		cl.cancel()
		c.mu.Unlock()
		close(cl.done)
	}()

	select {
	case c.sem <- struct{}{}:
		acquired = true
	case <-fetchCtx.Done():
		cl.err = fetchCtx.Err()
		return
	}

	c.mu.Lock()
	c.curInFlight++
	if c.curInFlight > c.maxInFlight {
		c.maxInFlight = c.curInFlight
	}
	c.mu.Unlock()

	val, err := c.fetch(fetchCtx, key)
	if err != nil {
		cl.err = err
		return
	}
	cl.val = append([]byte(nil), val...)
}
"""

BROKEN_BASELINE = """package sfcache

import (
	"context"
	"sync"
)

type FetchFunc func(ctx context.Context, key string) ([]byte, error)

type Stats struct {
	Hits                int64
	Misses              int64
	InFlight            int64
	MaxObservedInFlight int64
}

type Cache struct {
	mu      sync.Mutex
	fetch   FetchFunc
	entries map[string][]byte
	stats   Stats
}

func New(maxInFlight int, fetch FetchFunc) *Cache {
	return &Cache{fetch: fetch, entries: make(map[string][]byte)}
}

func (c *Cache) Stats() Stats { return c.stats } // BUG: race + wrong stats

func (c *Cache) Invalidate(key string) {
	c.mu.Lock()
	delete(c.entries, key)
	c.mu.Unlock()
}

func (c *Cache) Get(ctx context.Context, key string) ([]byte, error) {
	// BUG: holds lock across fetch, no single-flight, no maxInFlight, no cooperative cancel
	c.mu.Lock()
	defer c.mu.Unlock()
	if v, ok := c.entries[key]; ok {
		c.stats.Hits++
		return v, nil
	}
	c.stats.Misses++
	v, err := c.fetch(ctx, key)
	if err == nil {
		c.entries[key] = v
	}
	return v, err
}
"""

HIDDEN_TEST_GO = r"""package sfcache

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestBasicHitMissAndCopy(t *testing.T) {
	var calls atomic.Int64
	c := New(4, func(ctx context.Context, key string) ([]byte, error) {
		calls.Add(1)
		return []byte("val-" + key), nil
	})
	v1, err := c.Get(context.Background(), "k1")
	if err != nil || string(v1) != "val-k1" {
		t.Fatalf("unexpected v1=%q err=%v", v1, err)
	}
	v1[0] = 'X' // mutate caller slice
	v2, err := c.Get(context.Background(), "k1")
	if err != nil || string(v2) != "val-k1" {
		t.Fatalf("cache corrupted by caller mutation: %q", v2)
	}
	st := c.Stats()
	if calls.Load() != 1 || st.Hits != 1 || st.Misses != 1 {
		t.Fatalf("bad stats=%+v calls=%d", st, calls.Load())
	}
}

func TestSingleFlightAndMaxInFlightCap(t *testing.T) {
	var calls atomic.Int64
	var cur atomic.Int64
	var maxCur atomic.Int64
	gate := make(chan struct{})

	c := New(3, func(ctx context.Context, key string) ([]byte, error) {
		calls.Add(1)
		n := cur.Add(1)
		for {
			prev := maxCur.Load()
			if n <= prev || maxCur.CompareAndSwap(prev, n) {
				break
			}
		}
		<-gate
		cur.Add(-1)
		return []byte(key), nil
	})

	var wg sync.WaitGroup
	// 12 concurrent calls across 6 keys -> only 6 misses, max 3 in flight
	for i := 0; i < 12; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			k := fmt.Sprintf("k%d", i%6)
			got, err := c.Get(context.Background(), k)
			if err != nil || string(got) != k {
				t.Errorf("Get(%s) = %q, %v", k, got, err)
			}
		}(i)
	}
	time.Sleep(80 * time.Millisecond)
	close(gate)
	wg.Wait()

	st := c.Stats()
	if calls.Load() != 6 {
		t.Fatalf("expected 6 single-flight calls, got %d", calls.Load())
	}
	if maxCur.Load() > 3 || st.MaxObservedInFlight > 3 {
		t.Fatalf("exceeded maxInFlight=3: curMax=%d stats=%+v", maxCur.Load(), st)
	}
	if st.InFlight != 0 {
		t.Fatalf("expected InFlight=0 at rest, got %d", st.InFlight)
	}
}

func TestPartialWaiterCancelKeepsFetchAlive(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	var fetchCanceled atomic.Bool

	c := New(2, func(ctx context.Context, key string) ([]byte, error) {
		close(started)
		select {
		case <-ctx.Done():
			fetchCanceled.Store(true)
			return nil, ctx.Err()
		case <-release:
			return []byte("ok"), nil
		}
	})

	ctxA, cancelA := context.WithCancel(context.Background())
	var wg sync.WaitGroup
	var errA, errB error
	var resB []byte

	wg.Add(2)
	go func() {
		defer wg.Done()
		_, errA = c.Get(ctxA, "shared")
	}()
	<-started
	go func() {
		defer wg.Done()
		resB, errB = c.Get(context.Background(), "shared")
	}()
	time.Sleep(30 * time.Millisecond)
	cancelA()
	time.Sleep(40 * time.Millisecond)
	if fetchCanceled.Load() {
		t.Fatal("fetch canceled while waiter B was still active")
	}
	close(release)
	wg.Wait()

	if !errors.Is(errA, context.Canceled) {
		t.Fatalf("expected waiter A canceled, got %v", errA)
	}
	if errB != nil || string(resB) != "ok" {
		t.Fatalf("waiter B failed: res=%q err=%v", resB, errB)
	}
}

func TestAllWaitersCancelAbortsFetchAndFreesSlot(t *testing.T) {
	started := make(chan struct{})
	canceled := make(chan struct{})
	c := New(1, func(ctx context.Context, key string) ([]byte, error) {
		if key == "slow" {
			close(started)
			<-ctx.Done()
			close(canceled)
			return nil, ctx.Err()
		}
		return []byte("fast"), nil
	})

	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() {
		_, err := c.Get(ctx, "slow")
		errCh <- err
	}()
	<-started
	cancel()

	select {
	case <-canceled:
	case <-time.After(2 * time.Second):
		t.Fatal("fetch context was not canceled after all waiters canceled")
	}
	if err := <-errCh; !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}

	// Ensure semaphore slot (cap=1) is free for subsequent key
	got, err := c.Get(context.Background(), "next")
	if err != nil || string(got) != "fast" {
		t.Fatalf("slot leaked after total cancel: got=%q err=%v", got, err)
	}
}

func TestErrorsPanicsNotCachedAndInvalidateInFlight(t *testing.T) {
	var seq atomic.Int64
	inFlightStarted := make(chan struct{})
	release := make(chan struct{})

	c := New(2, func(ctx context.Context, key string) ([]byte, error) {
		if key == "err" {
			n := seq.Add(1)
			if n == 1 {
				return nil, errors.New("boom")
			}
			return []byte("recovered"), nil
		}
		if key == "panic" {
			n := seq.Add(1)
			if n <= 100 {
				panic("kaboom")
			}
		}
		if key == "inv" {
			n := seq.Add(1)
			if n == 1001 {
				close(inFlightStarted)
				<-release
				return []byte("stale-v1"), nil
			}
			return []byte(fmt.Sprintf("fresh-%d", n)), nil
		}
		return []byte("ok"), nil
	})

	if _, err := c.Get(context.Background(), "err"); err == nil {
		t.Fatal("expected error")
	}
	got, err := c.Get(context.Background(), "err")
	if err != nil || string(got) != "recovered" {
		t.Fatalf("error should not be cached: %q %v", got, err)
	}

	if _, err := c.Get(context.Background(), "panic"); err == nil {
		t.Fatal("expected panic converted to error")
	}

	seq.Store(1000)
	var wg sync.WaitGroup
	wg.Add(1)
	var staleRes []byte
	var staleErr error
	go func() {
		defer wg.Done()
		staleRes, staleErr = c.Get(context.Background(), "inv")
	}()
	<-inFlightStarted
	c.Invalidate("inv")
	close(release)
	wg.Wait()
	if staleErr != nil || !bytes.Equal(staleRes, []byte("stale-v1")) {
		t.Fatalf("expected waiter to receive stale-v1, got %q %v", staleRes, staleErr)
	}

	fresh, err := c.Get(context.Background(), "inv")
	if err != nil || string(fresh) != "fresh-1002" {
		t.Fatalf("invalidated in-flight write polluted cache: got %q err=%v", fresh, err)
	}
}

func TestStress200GoroutinesRace(t *testing.T) {
	c := New(4, func(ctx context.Context, key string) ([]byte, error) {
		time.Sleep(time.Millisecond)
		return []byte("v:" + key), nil
	})
	var wg sync.WaitGroup
	for i := 0; i < 200; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
			defer cancel()
			k := fmt.Sprintf("key-%d", i%15)
			if i%29 == 0 {
				c.Invalidate(k)
				return
			}
			_, _ = c.Get(ctx, k)
		}(i)
	}
	wg.Wait()
	st := c.Stats()
	if st.MaxObservedInFlight > 4 {
		t.Fatalf("MaxObservedInFlight=%d > 4", st.MaxObservedInFlight)
	}
}
"""


def grade(response_text: str) -> dict[str, Any]:
    code = extract_code_block(response_text, ("go", "golang"))
    if not code:
        return {"score": 0.0, "passed": 0, "total": 6, "details": ["no ```go``` block found"]}
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / "go.mod").write_text("module sfcache\n\ngo 1.22\n", encoding="utf-8")
        (p / "sfcache.go").write_text(code, encoding="utf-8")
        (p / "sfcache_test.go").write_text(HIDDEN_TEST_GO, encoding="utf-8")
        rc, out, err, elapsed, timed_out = run_cmd(
            ["go", "test", "-race", "-v", "-count=1", "-timeout", "25s", "./..."],
            p,
            timeout=35.0,
        )
    if timed_out:
        return {"score": 0.0, "passed": 0, "total": 6, "details": ["go test -race timed out"]}

    tests = [
        "TestBasicHitMissAndCopy",
        "TestSingleFlightAndMaxInFlightCap",
        "TestPartialWaiterCancelKeepsFetchAlive",
        "TestAllWaitersCancelAbortsFetchAndFreesSlot",
        "TestErrorsPanicsNotCachedAndInvalidateInFlight",
        "TestStress200GoroutinesRace",
    ]
    passed = 0
    details: list[str] = []
    combined = out + "\n" + err
    if "WARNING: DATA RACE" in combined:
        details.append("DATA RACE detected by go test -race")
    for tname in tests:
        if re.search(rf"^--- PASS: {re.escape(tname)}\b", out, re.M):
            passed += 1
        elif re.search(rf"^--- FAIL: {re.escape(tname)}\b", out, re.M):
            details.append(f"{tname} FAILED")
        else:
            details.append(f"{tname} did not run (compile/race/panic)")

    if rc == 0 and "WARNING: DATA RACE" not in combined and passed == len(tests):
        return {"score": 10.0, "passed": passed, "total": len(tests), "details": []}
    if not details:
        details.append(combined.strip()[-400:])
    score = round(10.0 * passed / len(tests), 2)
    if "WARNING: DATA RACE" in combined:
        score = max(0.0, round(score - 3.0, 2))
    return {"score": score, "passed": passed, "total": len(tests), "details": details}


TASK = {
    "id": "c3_go_singleflight",
    "track": "C",
    "title": "Bounded Single-Flight Cache (Go -race)",
    "language": "go",
    "prompt": PROMPT,
    "reference": f"```go\n{REFERENCE}\n```",
    "broken_baseline": f"```go\n{BROKEN_BASELINE}\n```",
    "grade": grade,
}
