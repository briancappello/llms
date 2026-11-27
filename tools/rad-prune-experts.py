#!/usr/bin/env python3
"""rad-prune-experts.py -- keep a subset of each layer's routed experts in a Radiance .rad container.

    rad-prune-experts.py SRC.rad KEPT.json OUT.rad [--layers 0-39] [--dry-run]

KEPT.json is ISTA-DASLab's kept-experts.json: {"kept_experts": {"<layer>": [ids...]}}. Expert j of
layer L in OUT is expert kept[L][j] of SRC. Per pruned layer it rewrites:
  - the expert entries (directory + planes), renumbered 0..n-1 at the layer's original stride from
    its original base, data copied from the kept experts;
  - every non-expert entry of that layer whose shape[0] equals the layer's expert count (the router
    weight [E, D] and router bias [E], plain f32/bf16 single-plane rows): rows sliced in place;
  - the expert profile rows of that layer (filtered, renumbered);
  - the trunk's expert-count metadata (`n_expert`, `n_routed_experts`, `text_config.n_routed_experts`,
    `expert_count`; the drafter's `dspark*` keys are left alone).
Everything else (drafter layers, Engram table, vocab, strings) is copied at its original offset.
The output keeps the source's size as a sparse file: the dropped experts' space is a hole.
"""
import argparse, json, os, struct, sys

HDR = 248
ENT = 136
PLN = 16
PRF = 16
KV = 24


def parse_layers(s):
    out = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("kept")
    ap.add_argument("out")
    ap.add_argument("--layers", default=None, help="layers to prune (default: every layer in KEPT)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    kept_all = {int(k): v for k, v in json.load(open(a.kept))["kept_experts"].items()}
    layers = parse_layers(a.layers) if a.layers else set(kept_all)

    fd = os.open(a.src, os.O_RDONLY)
    size = os.fstat(fd).st_size

    def rd(off, n):
        b = os.pread(fd, n, off)
        if len(b) != n:
            sys.exit(f"short read at {off}")
        return b

    hdr = bytearray(rd(0, HDR))
    f = list(struct.unpack_from("<IIQ" + "Q" * 21, hdr, 0))
    magic, ver, file_bytes = f[0], f[1], f[2]
    (str_off, str_bytes, meta_off, meta_count, dir_off, dir_count, plane_off, plane_count,
     enc_off, enc_count, vocab_off, vocab_bytes, prof_off, prof_count, data_off, data_bytes) = f[8:24]
    if magic != 0x31444152 or ver != 2:
        sys.exit("not a RAD1 v2 container")
    if file_bytes != size:
        sys.exit(f"file is {size} bytes, header says {file_bytes}")

    strs = rd(str_off, str_bytes)

    def S(o):
        return strs[o:strs.index(b"\0", o)].decode()

    name_off = {}
    o = 0
    while o < len(strs):
        e = strs.index(b"\0", o)
        name_off.setdefault(strs[o:e].decode(errors="replace"), o)
        o = e + 1

    D = bytearray(rd(dir_off, ENT * dir_count))
    P = bytearray(rd(plane_off, PLN * plane_count))
    M = bytearray(rd(meta_off, KV * meta_count))
    R = rd(prof_off, PRF * prof_count)

    def ent(i):
        b = D[i * ENT:(i + 1) * ENT]
        name, qz, opt, enc, rank = struct.unpack_from("<QQQII", b, 0)
        shape = list(struct.unpack_from("<6q", b, 32))
        layer, expert, slot, npl = struct.unpack_from("<iiiI", b, 80)
        pf, off, by = struct.unpack_from("<QQQ", b, 96)
        return dict(i=i, raw=bytearray(b), name=name, enc=enc, rank=rank, shape=shape, layer=layer,
                    expert=expert, slot=slot, npl=npl, pf=pf, off=off, by=by)

    E = [ent(i) for i in range(dir_count)]
    planes = [struct.unpack_from("<QQ", P, k * PLN) for k in range(plane_count)]

    # expert groups
    groups = {}
    for e in E:
        if e["expert"] >= 0:
            g = groups.setdefault(e["layer"], {"n": 0, "slots": 0, "first": e["i"]})
            g["n"] = max(g["n"], e["expert"] + 1)
            g["slots"] = max(g["slots"], e["slot"] + 1)
    for L in layers:
        if L not in groups:
            sys.exit(f"layer {L} has no experts")
        k = kept_all[L]
        g = groups[L]
        if sorted(set(k)) != sorted(k) or min(k) < 0 or max(k) >= g["n"]:
            sys.exit(f"layer {L}: kept list invalid for {g['n']} experts")
        if len(k) % 2:
            sys.exit(f"layer {L}: deepseek41 needs an even expert count")
        e0 = E[g["first"]]
        e1 = E[g["first"] + g["slots"]]
        g["base"], g["stride"] = e0["off"], e1["off"] - e0["off"]

    # plan: list of (src_off, dst_off, bytes) copies; new directory/plane tables
    copies = []
    new_E, new_P = [], []
    sliced = []
    i = 0
    n_new = {L: len(kept_all[L]) for L in layers}

    def emit(e, delta, plane_bytes=None, new_bytes=None, shape0=None, expert=None, name=None):
        raw = bytearray(e["raw"])
        pf_new = len(new_P)
        for k in range(e["npl"]):
            po, pb = planes[e["pf"] + k]
            if plane_bytes is not None:
                pb = plane_bytes[k]
            new_P.append((po + delta, pb))
        struct.pack_into("<Q", raw, 96, pf_new)
        struct.pack_into("<Q", raw, 104, e["off"] + delta)
        if new_bytes is not None:
            struct.pack_into("<Q", raw, 112, new_bytes)
        if shape0 is not None:
            struct.pack_into("<q", raw, 32, shape0)
        if expert is not None:
            struct.pack_into("<i", raw, 84, expert)
        if name is not None:
            struct.pack_into("<Q", raw, 0, name)
        new_E.append(raw)

    while i < dir_count:
        e = E[i]
        L = e["layer"]
        if e["expert"] >= 0 and L in layers:
            g = groups[L]
            ns = g["slots"]
            for j, src_id in enumerate(kept_all[L]):
                for s in range(ns):
                    se = E[g["first"] + src_id * ns + s]
                    de = E[g["first"] + j * ns + s]          # the entry whose name/offset slot j has
                    assert se["expert"] == src_id and se["slot"] == s and de["expert"] == j
                    delta = de["off"] - se["off"]
                    assert delta == (j - src_id) * g["stride"]
                    emit(se, delta, expert=j, name=de["name"])
                    copies.append((se["off"], de["off"], se["by"]))
            i = g["first"] + g["n"] * ns
            continue
        if e["expert"] < 0 and L in layers and e["rank"] >= 1 and e["shape"][0] == groups[L]["n"]:
            # router weight / bias: plain rows, one plane
            if e["npl"] != 1:
                sys.exit(f"{S(e['name'])}: {e['npl']} planes, expected 1")
            po, pb = planes[e["pf"]]
            rows = e["shape"][0]
            if pb % rows:
                sys.exit(f"{S(e['name'])}: plane bytes {pb} not whole rows")
            rb = pb // rows
            keep = kept_all[L]
            sliced.append((S(e["name"]), rows, len(keep), rb))
            emit(e, 0, plane_bytes=[rb * len(keep)], new_bytes=(po - e["off"]) + rb * len(keep),
                 shape0=len(keep))
            copies.append(("rows", po, rb, keep))
            i += 1
            continue
        emit(e, 0)
        copies.append((e["off"], e["off"], e["by"]))
        i += 1

    # metadata
    mk = []
    for m in range(meta_count):
        k, t, _pad, v = struct.unpack_from("<QIIq", M, m * KV)
        key = S(k)
        if key.split(".")[-1] in ("n_expert", "n_routed_experts", "expert_count") and "dspark" not in key:
            new_n = set(n_new.values())
            if len(new_n) != 1:
                sys.exit("layers pruned to different counts; expert_count cannot express it")
            n = new_n.pop()
            if t == 1:
                mk.append((key, v, n))
                struct.pack_into("<q", M, m * KV + 16, n)
            elif t == 2:
                # a string value: point it at an existing "<n>" in the string blob (the blob
                # cannot grow in place, the vocab follows it)
                if str(n) not in name_off:
                    sys.exit(f"meta {key}: no string '{n}' in the blob to point at")
                mk.append((key, S(v), str(n)))
                struct.pack_into("<q", M, m * KV + 16, name_off[str(n)])
            else:
                sys.exit(f"meta {key} has type {t}")

    # profile
    newR = bytearray()
    for r in range(prof_count):
        L, x, share, res = struct.unpack_from("<iiff", R, r * PRF)
        if L in layers:
            k = kept_all[L]
            if x not in k:
                continue
            x = k.index(x)
        newR += struct.pack("<iiff", L, x, share, res)

    print(f"source  {a.src}  {size} bytes, {dir_count} entries, {plane_count} planes")
    print(f"pruned  layers {min(layers)}-{max(layers)} ({len(layers)}), experts {groups[min(layers)]['n']} -> {set(n_new.values())}")
    print(f"output  {len(new_E)} entries, {len(new_P)} planes, profile {prof_count} -> {len(newR)//PRF} rows")
    print(f"meta    {mk}")
    print(f"sliced  {len(sliced)} router tensors, e.g. {sliced[:2]}")
    data = sum(c[2] for c in copies if c[0] != "rows") + sum(c[2] * len(c[3]) for c in copies if c[0] == "rows")
    print(f"data    {data / 2**30:.2f} GiB to write (source blob {data_bytes / 2**30:.2f} GiB)")
    if a.dry_run:
        return

    # header
    struct.pack_into("<Q", hdr, 8 + 8 + 40 + 8 * 5, len(new_E))      # dir_count
    struct.pack_into("<Q", hdr, 8 + 8 + 40 + 8 * 7, len(new_P))      # plane_count
    struct.pack_into("<Q", hdr, 8 + 8 + 40 + 8 * 13, len(newR) // PRF)  # prof_count
    assert struct.unpack_from("<Q", hdr, 8 + 8 + 40 + 8 * 4)[0] == dir_off

    out = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.ftruncate(out, size)

    def wr(off, b):
        n = os.pwrite(out, b, off)
        if n != len(b):
            sys.exit(f"short write at {off}")

    # tables region before the blob: copy it whole, then overwrite the changed tables
    done = 0
    while done < data_off:
        n = min(64 << 20, data_off - done)
        wr(done, rd(done, n))
        done += n
    wr(0, bytes(hdr))
    wr(meta_off, bytes(M))
    wr(dir_off, b"".join(bytes(x) for x in new_E))
    wr(plane_off, b"".join(struct.pack("<QQ", *p) for p in new_P))
    wr(prof_off, bytes(newR))
    # tables after the blob (strings, vocab): copied as they are
    tail = min(str_off, vocab_off)
    if tail >= data_off + data_bytes:
        done = tail
        while done < size:
            n = min(64 << 20, size - done)
            wr(done, rd(done, n))
            done += n

    total = data
    written = 0
    last = 0
    for c in copies:
        if c[0] == "rows":
            _, po, rb, keep = c
            buf = rd(po, rb * (max(keep) + 1))
            wr(po, b"".join(buf[x * rb:(x + 1) * rb] for x in keep))
            written += rb * len(keep)
            continue
        so, do, n = c
        while n > 0:
            k = os.copy_file_range(fd, out, min(n, 1 << 30), so, do)
            if k <= 0:
                sys.exit(f"copy_file_range failed at {so}")
            so += k
            do += k
            n -= k
            written += k
        if written - last > 8 << 30:
            last = written
            print(f"  {written / 2**30:.1f} / {total / 2**30:.1f} GiB", flush=True)
    os.fsync(out)
    os.close(out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
