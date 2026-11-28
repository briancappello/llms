#!/usr/bin/env python3
"""Side-by-side HTML page of the smarts probe: each prompt, then every model's answer in its own column.

    compare_html.py RESULTS_DIR MODEL [MODEL ...] [--set v1|v2] [-o OUT.html]

RESULTS_DIR holds run.py's MODEL.json files and (optionally) scores.md, whose score table is shown
per prompt. Answers are rendered as Markdown (headings, lists, tables, code blocks) with a small
built-in converter, so the page is a single self-contained file with no network access; the thinking
of each answer is in a collapsed block. Serve it with e.g.
    python3 -m http.server 8765 --bind 127.0.0.1 --directory RESULTS_DIR
"""
import argparse, html, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))


def md(text):
    """Small Markdown -> HTML: fenced code, headings, tables, lists, bold/italic/inline code."""
    if not text:
        return "<p><em>(empty)</em></p>"
    out, lines, i = [], text.split("\n"), 0

    def inline(s):
        s = html.escape(s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"(?<![*\w])\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", s)
        return s

    while i < len(lines):
        ln = lines[i]
        m = re.match(r"^\s*```(\w*)", ln)
        if m:
            lang, buf, i = m.group(1), [], i + 1
            while i < len(lines) and not re.match(r"^\s*```", lines[i]):
                buf.append(lines[i]); i += 1
            out.append(f'<pre class="code" data-lang="{html.escape(lang)}"><code>'
                       f"{html.escape(chr(10).join(buf))}</code></pre>")
            i += 1
            continue
        m = re.match(r"^(#{1,6})\s+(.*)", ln)
        if m:
            n = min(len(m.group(1)) + 2, 6)
            out.append(f"<h{n}>{inline(m.group(2))}</h{n}>"); i += 1
            continue
        if ln.strip().startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            hdr = [c.strip() for c in ln.strip().strip("|").split("|")]
            rows, i = [], i + 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")]); i += 1
            t = "<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in hdr) + "</tr>"
            t += "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows)
            out.append(t + "</table>")
            continue
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", ln)
        if m:
            tag = "ol" if m.group(2)[0].isdigit() else "ul"
            items = []
            while i < len(lines):
                m2 = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", lines[i])
                if m2:
                    items.append(inline(m2.group(3))); i += 1
                elif lines[i].startswith("  ") and lines[i].strip() and items and not re.match(r"^\s*```", lines[i]):
                    items[-1] += "<br>" + inline(lines[i].strip()); i += 1
                else:
                    break
            out.append(f"<{tag}>" + "".join(f"<li>{x}</li>" for x in items) + f"</{tag}>")
            continue
        if not ln.strip():
            i += 1
            continue
        buf = []
        while i < len(lines) and lines[i].strip() and not re.match(r"^\s*(```|#{1,6}\s|\||([-*]|\d+\.)\s)", lines[i]):
            buf.append(inline(lines[i])); i += 1
        if not buf:
            buf.append(inline(lines[i])); i += 1
        out.append("<p>" + "<br>".join(buf) + "</p>")
    return "\n".join(out)


def scores_from(path):
    """{prompt_id: {model: cell}} and the raw Markdown, from scores.md's first table."""
    if not os.path.exists(path):
        return {}, ""
    text = open(path).read()
    lines = text.split("\n")
    table = {}
    for k, ln in enumerate(lines):
        if ln.startswith("| prompt |"):
            models = [c.strip() for c in ln.strip().strip("|").split("|")][1:]
            for row in lines[k + 2:]:
                if not row.startswith("|"):
                    break
                cells = [c.strip() for c in row.strip().strip("|").split("|")]
                key = re.sub(r"\*", "", cells[0]).split(" ")[0]
                table[key] = dict(zip(models, cells[1:]))
            break
    return table, text


CSS = """
body{font:14px/1.45 system-ui,sans-serif;margin:0;background:#f6f7f9;color:#1c1e21}
header{padding:14px 20px;background:#1c2733;color:#fff;position:sticky;top:0;z-index:5}
header h1{margin:0;font-size:18px} header p{margin:4px 0 0;opacity:.8;font-size:12px}
nav{padding:8px 20px;background:#e9edf2;font-size:13px} nav a{margin-right:12px}
section.prompt{margin:18px 20px;background:#fff;border:1px solid #d9dde3;border-radius:6px}
.ph{padding:12px 16px;border-bottom:1px solid #e3e6ea;background:#fbfcfd}
.ph h2{margin:0 0 6px;font-size:16px} .ph pre{white-space:pre-wrap;margin:0;font:13px/1.4 ui-monospace,monospace;background:#f1f3f6;padding:8px;border-radius:4px}
.grid{display:grid;gap:0}
.col{padding:12px 14px;border-right:1px solid #eceef1;min-width:0;overflow-x:auto}
.col:last-child{border-right:0}
.col h3{margin:0 0 6px;font-size:14px}
.meta{font-size:12px;color:#5b6573;margin-bottom:8px}
.score{display:inline-block;background:#e6f0ff;color:#0b4fb3;border-radius:4px;padding:1px 6px;font-weight:600;margin-right:6px}
pre.code{background:#0f1720;color:#e6edf3;padding:8px 10px;border-radius:4px;overflow-x:auto;font:12px/1.4 ui-monospace,monospace}
code{font:12.5px ui-monospace,monospace;background:#eef1f4;padding:0 3px;border-radius:3px} pre.code code{background:none;padding:0}
table{border-collapse:collapse;margin:6px 0;font-size:13px} th,td{border:1px solid #d9dde3;padding:3px 6px;text-align:left;vertical-align:top}
details{margin-top:10px} summary{cursor:pointer;color:#5b6573;font-size:12px}
details pre{white-space:pre-wrap;max-height:420px;overflow:auto;background:#f6f7f9;padding:8px;font:12px/1.4 ui-monospace,monospace;border-radius:4px}
#scores{margin:18px 20px;background:#fff;border:1px solid #d9dde3;border-radius:6px;padding:12px 16px}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("models", nargs="+")
    ap.add_argument("-o", "--out")
    ap.add_argument("--set", default=None, choices=["v1", "v2"], help="prompt set (default: the results' own)")
    ap.add_argument("--reasoning-chars", type=int, default=60000,
                    help="thinking shown per answer (head and tail beyond this; a loop can be 1M+ chars)")
    a = ap.parse_args()
    data = {m: json.load(open(os.path.join(a.dir, f"{m}.json"))) for m in a.models}
    sets = {d.get("_meta", {}).get("set", "v1") for d in data.values()}
    if len(sets) > 1 or (a.set and {a.set} != sets):
        raise SystemExit(f"results mix prompt sets {sorted(sets)}: compare one set at a time")
    from run import load_prompts
    prompt_set = sets.pop()
    prompts = load_prompts(prompt_set)
    score, score_md = scores_from(os.path.join(a.dir, "scores.md"))
    out = a.out or os.path.join(a.dir, "compare-" + "-vs-".join(a.models) + ".html")

    def reasoning_block(r):
        if not r:
            return ""
        n = len(r)
        if n > a.reasoning_chars:
            h = a.reasoning_chars // 2
            r = r[:h] + f"\n\n[... {n - 2 * h:,} characters cut ...]\n\n" + r[-h:]
        return f"<details><summary>thinking ({n:,} chars)</summary><pre>{html.escape(r)}</pre></details>"

    cols = f"grid-template-columns:repeat({len(a.models)},minmax(0,1fr))"
    body = [f"<header><h1>Smarts probe side by side: {' vs '.join(map(html.escape, a.models))}</h1>"
            f"<p>{html.escape(os.path.abspath(a.dir))} &middot; prompt set {prompt_set} &middot; method: bench/quality/smarts/README.md &middot; "
            f"one run per prompt, models served as configured in llama-swap</p></header>",
            "<nav>" + "".join(f'<a href="#{p["id"]}">{p["id"]}</a>' for p in prompts) + '<a href="#scores">scores &amp; reasons</a></nav>']
    for p in prompts:
        body.append(f'<section class="prompt" id="{p["id"]}"><div class="ph"><h2>{p["id"]} '
                    f'<small>({html.escape(p["kind"])})</small></h2><pre>{html.escape(p["prompt"])}</pre></div>'
                    f'<div class="grid" style="{cols}">')
        for m in a.models:
            r = data[m].get(p["id"], {})
            u = r.get("usage") or {}
            sc = score.get(p["id"], {}).get(m)
            meta = (f'<span class="score">{html.escape(sc)}</span>' if sc else "") + \
                   f'{u.get("completion_tokens", "?")} tokens &middot; {r.get("wall_s", "?")} s &middot; finish {r.get("finish")}'
            ans = md(r.get("content")) if "error" not in r else f"<p><strong>error</strong> {html.escape(r['error'])}</p>"
            body.append(f'<div class="col"><h3>{html.escape(m)}</h3><div class="meta">{meta}</div>{ans}'
                        f'{reasoning_block(r.get("reasoning"))}</div>')
        body.append("</div></section>")
    if score_md:
        body.append(f'<div id="scores">{md(score_md)}</div>')
    page = (f"<!doctype html><html><head><meta charset='utf-8'><title>smarts: {' vs '.join(a.models)}</title>"
            f"<style>{CSS}</style></head><body>{''.join(body)}</body></html>")
    open(out, "w").write(page)
    print("wrote", out, f"({len(page) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
