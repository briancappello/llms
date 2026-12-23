"""Hybrid engine installers (cached artifact -> upstream release -> source build) and model fetchers."""

import base64
from pathlib import Path
import shlex
import urllib.parse

from ..errors import ManagerError
from .catalog import (
    BLACKWELL_CUDA_ARCHS,
    UNIFIED_COLAB_ARTIFACT_KEY,
    EngineSpec,
    HardwareSpec,
)
from .gcs import GCS_JSON_API, model_gcs_prefix, remote_gcs_pull_script
from .gcs_fuse import remote_stream_fuse_mount_script
from .planner import ResolvedTarget


def unified_artifact_filename(glibc_version: str = "") -> str:
    tag = f"-glibc{glibc_version}" if glibc_version else ""
    return f"{UNIFIED_COLAB_ARTIFACT_KEY}{tag}.tar.gz"


def artifact_filename(engine: EngineSpec, glibc_version: str = "") -> str:
    if engine.id == "mock":
        tag = f"-glibc{glibc_version}" if glibc_version else ""
        return f"{engine.artifact_key}{tag}.tar.gz"
    return unified_artifact_filename(glibc_version)


def mock_server_script() -> str:
    return """#!/usr/bin/env python3
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import time


def make_handler(model_id):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send(self, code, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok"})
            elif self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": model_id, "object": "model"}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            req = json.loads(raw.decode("utf-8") or "{}")
            if self.path == "/v1/chat/completions":
                messages = req.get("messages") or []
                last = messages[-1].get("content", "") if messages else ""
                reply = f"mock-ok:{model_id}:{last}"
                self._send(200, {
                    "id": f"chatcmpl-mock-{int(time.time())}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": req.get("model", model_id),
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": reply},
                        "finish_reason": "stop",
                    }],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 4, "total_tokens": 8},
                })
            else:
                self._send(404, {"error": "not found"})
    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model-id", default="tiny-smoke")
    args, _ = ap.parse_known_args()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.model_id))
    server.serve_forever()


if __name__ == "__main__":
    main()
"""


def _cache_restore_snippet(
    engine: EngineSpec,
    remote_root: str,
    target_dir: str,
    glibc_version: str,
    remote_cache_dir: str | None,
    artifact_url: str | None,
    gdrive_file_id: str | None = None,
    gcs_bucket: str | None = None,
    gcs_object_name: str | None = None,
) -> str:
    names = [artifact_filename(engine, glibc_version), artifact_filename(engine, "")]
    quoted_names = " ".join(shlex.quote(n) for n in dict.fromkeys(names))
    lines = [
        f"REMOTE_ROOT={shlex.quote(remote_root)}",
        f"TARGET_DIR={shlex.quote(target_dir)}",
        "CACHE_HIT=0",
        f"if [[ -x {shlex.quote(f'{remote_root}/{engine.server_relpath}')} ]]; then",
        "    echo '[engine] already installed, reusing existing prefix'",
        "    CACHE_HIT=1",
        "fi",
    ]
    if gcs_bucket and gcs_object_name:
        enc_obj = urllib.parse.quote(gcs_object_name, safe="")
        gcs_url = f"{GCS_JSON_API}/b/{urllib.parse.quote(gcs_bucket, safe='')}/o/{enc_obj}?alt=media"
        lines += [
            "if [[ \"$CACHE_HIT\" -eq 0 ]]; then",
            f"    echo '[image] streaming unified Blackwell image from gs://{gcs_bucket}/{gcs_object_name}'",
            "    mkdir -p \"$REMOTE_ROOT\"",
            "    GCS_HDRS=(-H \"Authorization: Bearer $GCS_ACCESS_TOKEN\")",
            "    if [[ -n \"${GCS_QUOTA_PROJECT:-}\" ]]; then GCS_HDRS+=(-H \"X-Goog-User-Project: $GCS_QUOTA_PROJECT\"); fi",
            f"    curl -fsSL \"${{GCS_HDRS[@]}}\" {shlex.quote(gcs_url)} | tar -xz -C \"$REMOTE_ROOT\"",
            "    if [[ -x \"$REMOTE_ROOT/post-restore.sh\" ]]; then",
            "        \"$REMOTE_ROOT/post-restore.sh\" \"$REMOTE_ROOT\"",
            "    fi",
            f"    if [[ -x {shlex.quote(f'{remote_root}/{engine.server_relpath}')} ]]; then CACHE_HIT=1; fi",
            "fi",
        ]
    if gdrive_file_id:
        gdrive_url = f"https://www.googleapis.com/drive/v3/files/{gdrive_file_id}?alt=media"
        lines += [
            "if [[ \"$CACHE_HIT\" -eq 0 ]]; then",
            f"    echo '[image] streaming unified Blackwell image from Google Drive (id={gdrive_file_id})'",
            "    mkdir -p \"$REMOTE_ROOT\"",
            "    GDRIVE_HDRS=(-H \"Authorization: Bearer $GDRIVE_ACCESS_TOKEN\")",
            "    if [[ -n \"${GDRIVE_QUOTA_PROJECT:-}\" ]]; then GDRIVE_HDRS+=(-H \"X-Goog-User-Project: $GDRIVE_QUOTA_PROJECT\"); fi",
            f"    curl -fsSL \"${{GDRIVE_HDRS[@]}}\" {shlex.quote(gdrive_url)} | tar -xz -C \"$REMOTE_ROOT\"",
            "    if [[ -x \"$REMOTE_ROOT/post-restore.sh\" ]]; then",
            "        \"$REMOTE_ROOT/post-restore.sh\" \"$REMOTE_ROOT\"",
            "    fi",
            f"    if [[ -x {shlex.quote(f'{remote_root}/{engine.server_relpath}')} ]]; then CACHE_HIT=1; fi",
            "fi",
        ]
    if remote_cache_dir:
        lines += [
            "if [[ \"$CACHE_HIT\" -eq 0 ]]; then",
            f"    for fname in {quoted_names}; do",
            f"        cand={shlex.quote(remote_cache_dir)}/\"$fname\"",
            "        if [[ -f \"$cand\" ]]; then",
            "            echo \"[image] restoring unified Blackwell image $cand\"",
            "            mkdir -p \"$REMOTE_ROOT\"",
            "            tar -xzf \"$cand\" -C \"$REMOTE_ROOT\"",
            "            if [[ -x \"$REMOTE_ROOT/post-restore.sh\" ]]; then",
            "                \"$REMOTE_ROOT/post-restore.sh\" \"$REMOTE_ROOT\"",
            "            fi",
            f"            if [[ -x {shlex.quote(f'{remote_root}/{engine.server_relpath}')} ]]; then CACHE_HIT=1; fi",
            "            break",
            "        fi",
            "    done",
            "fi",
        ]
    if artifact_url:
        base = artifact_url.rstrip("/")
        lines += [
            "if [[ \"$CACHE_HIT\" -eq 0 ]]; then",
            f"    for fname in {quoted_names}; do",
            f"        url={shlex.quote(base)}/\"$fname\"",
            "        if curl -fsSL --head \"$url\" >/dev/null 2>&1; then",
            "            echo \"[image] downloading unified Blackwell image $url\"",
            "            mkdir -p \"$REMOTE_ROOT\"",
            "            curl -fsSL \"$url\" | tar -xz -C \"$REMOTE_ROOT\"",
            "            if [[ -x \"$REMOTE_ROOT/post-restore.sh\" ]]; then",
            "                \"$REMOTE_ROOT/post-restore.sh\" \"$REMOTE_ROOT\"",
            "            fi",
            f"            if [[ -x {shlex.quote(f'{remote_root}/{engine.server_relpath}')} ]]; then CACHE_HIT=1; fi",
            "            break",
            "        fi",
            "    done",
            "fi",
        ]
    return "\n".join(lines)


def _cache_save_snippet(engine: EngineSpec, remote_root: str, glibc_version: str,
                        remote_cache_dir: str | None, save_artifacts: bool) -> str:
    if not (save_artifacts and remote_cache_dir):
        return ""
    dest = f"{remote_cache_dir.rstrip('/')}/{artifact_filename(engine, glibc_version)}"
    return "\n".join([
        "if [[ \"$CACHE_HIT\" -eq 0 ]]; then",
        f"    mkdir -p {shlex.quote(remote_cache_dir)}",
        f"    echo '[image] saving unified Blackwell image to {dest}'",
        f"    tar --exclude='models' --exclude='engram' --exclude='cache' --exclude='logs' --exclude='artifact-cache' --exclude='src' --exclude='.venv' -czf {shlex.quote(dest)}.tmp -C {shlex.quote(remote_root)} . && mv -f {shlex.quote(dest)}.tmp {shlex.quote(dest)}",
        "fi",
    ])


def engine_install_script(
    engine: EngineSpec,
    *,
    remote_root: str,
    hardware: HardwareSpec,
    basalt_models: tuple[str, ...] = (),
    remote_cache_dir: str | None = None,
    artifact_url: str | None = None,
    gdrive_file_id: str | None = None,
    gcs_bucket: str | None = None,
    gcs_object_name: str | None = None,
    no_build: bool = False,
    save_artifacts: bool = False,
) -> str:
    """Return a bash script that installs the requested engine via cache or source build."""
    target_dir = f"{remote_root}/engines/{engine.id}"
    cc = ";".join(BLACKWELL_CUDA_ARCHS)
    glibc = hardware.glibc_version or ""

    if engine.id == "mock":
        return "\n".join([
            f"mkdir -p {shlex.quote(target_dir)}",
            f"cat <<'EOF' > {shlex.quote(f'{target_dir}/run-mock.sh')}",
            mock_server_script().rstrip(),
            "EOF",
            f"chmod +x {shlex.quote(f'{target_dir}/run-mock.sh')}",
        ])

    restore = _cache_restore_snippet(
        engine,
        remote_root,
        target_dir,
        glibc,
        remote_cache_dir,
        artifact_url,
        gdrive_file_id=gdrive_file_id,
        gcs_bucket=gcs_bucket,
        gcs_object_name=gcs_object_name,
    )
    save = _cache_save_snippet(engine, remote_root, glibc, remote_cache_dir, save_artifacts)
    no_build_guard = (
        f"if [[ \"$CACHE_HIT\" -eq 0 ]]; then echo 'error: no cached artifact for {engine.id} and --no-build set' >&2; exit 1; fi"
        if no_build
        else ""
    )

    if engine.id == "llama.cpp":
        build_block = "\n".join([
            "if [[ \"$CACHE_HIT\" -eq 0 ]]; then",
            f"    LLMS_OPT_DIR={shlex.quote(f'{remote_root}/opt')} LLMS_SRC_DIR={shlex.quote(f'{remote_root}/src/llama.cpp')} "
            f"{shlex.quote(f'{remote_root}/llms-src/bin/build-engine')} colab-cuda cuda --arch {shlex.quote(hardware.compute_capability or '120')}",
            f"    rm -rf {shlex.quote(target_dir)} && mkdir -p {shlex.quote(f'{remote_root}/engines')}",
            f"    ln -sfn {shlex.quote(f'{remote_root}/opt/llama.cpp-colab-cuda')} {shlex.quote(target_dir)}",
            "fi",
        ])
    elif engine.id == "exllamav3":
        extra = "cu12" if (hardware.cuda_version or "").startswith("12") else "cu13"
        build_block = "\n".join([
            "if [[ \"$CACHE_HIT\" -eq 0 ]]; then",
            f"    mkdir -p {shlex.quote(target_dir)}",
            f"    if [[ ! -d {shlex.quote(f'{target_dir}/tabbyAPI/.git')} ]]; then",
            f"        git clone --depth 1 {shlex.quote(engine.repo)} {shlex.quote(f'{target_dir}/tabbyAPI')}",
            "    fi",
            f"    uv venv --python 3.12 {shlex.quote(f'{target_dir}/.venv')}",
            f"    uv pip install --python {shlex.quote(f'{target_dir}/.venv/bin/python')} {shlex.quote(f'{target_dir}/tabbyAPI[{extra}]')}",
            "fi",
            f"\"{target_dir}/.venv/bin/python\" - <<'PY' || true",
            "import os, pathlib, py_compile",
            "import exllamav3",
            "p = pathlib.Path(exllamav3.__file__).parent / 'modules' / 'block_sparse_mlp_cpu.py'",
            "src = p.read_text(encoding='utf-8')",
            "if '_auto_split_k_map' not in src:",
            "    a1 = 'def promote_tick(ip):'",
            "    a2 = '    rows, ps.decide_rows = ps.decide_rows, None\\n    _split_promote_decide(ps, rows)'",
            "    a3 = '        budget, split_k = cpu_budget(ip)\\n        assert not (budget and split_k), _EXCLUSIVE\\n        split_layers = int(os.environ.get(\"EXL3_MOE_CPU_SPLIT_LAYERS\", 0))'",
            "    if a1 in src and a2 in src and a3 in src:",
            "        p1 = (",
            "            '_PROMOTE_INTERVAL = max(1, int(os.environ.get(\"EXL3_MOE_CPU_PROMOTE_INTERVAL\", 1)))\\n\\n'",
            "            'def _auto_split_k_map(config, num_experts: int, avg_split_k: int) -> dict[str, int]:\\n'",
            "            '    stats_path = os.environ.get(\"EXL3_MOE_CPU_SPLIT_STATS\")\\n'",
            "            '    layers = None\\n'",
            "            '    if stats_path:\\n'",
            "            '        import json\\n'",
            "            '        try:\\n'",
            "            '            d = json.load(open(stats_path))\\n'",
            "            '            layers = d.get(\"layers\", d) if isinstance(d, dict) else None\\n'",
            "            '        except (OSError, ValueError):\\n'",
            "            '            layers = None\\n'",
            "            '    if not layers:\\n'",
            "            '        layers = _expert_stats_load(config, num_experts)\\n'",
            "            '    valid = {k: v for k, v in (layers or {}).items() if isinstance(v, list) and len(v) == num_experts and sum(v) > 0}\\n'",
            "            '    if len(valid) < 2:\\n'",
            "            '        return {}\\n'",
            "            '    nL, E = len(valid), num_experts\\n'",
            "            '    spares = max(0, int(os.environ.get(\"EXL3_MOE_CPU_PROMOTE\", 4)))\\n'",
            "            '    if os.environ.get(\"EXL3_MOE_CPU_SWAP\", \"1\") == \"0\":\\n'",
            "            '        spares = 0\\n'",
            "            '    min_gpu = max(spares + 16, int(os.environ.get(\"EXL3_MOE_CPU_SPLIT_MIN_GPU\", 18)))\\n'",
            "            '    min_cpu = max(1, int(os.environ.get(\"EXL3_MOE_CPU_SPLIT_MIN_CPU\", 1)))\\n'",
            "            '    max_gpu = max(min_gpu, E - min_cpu)\\n'",
            "            '    total_gpu_budget = nL * (E - avg_split_k)\\n'",
            "            '    gpu_slots = {k: min_gpu for k in valid}\\n'",
            "            '    rem = total_gpu_budget - nL * min_gpu\\n'",
            "            '    if rem > 0:\\n'",
            "            '        cand = []\\n'",
            "            '        for k, cnts in valid.items():\\n'",
            "            '            tot = float(sum(cnts))\\n'",
            "            '            ps = sorted((c / tot for c in cnts), reverse=True)\\n'",
            "            '            base_res = max(0, min_gpu - spares)\\n'",
            "            '            max_res = max(base_res, max_gpu - spares)\\n'",
            "            '            for r in range(base_res, min(E, max_res)):\\n'",
            "            '                cand.append((ps[r], k))\\n'",
            "            '        cand.sort(reverse=True)\\n'",
            "            '        for _, k in cand[:rem]:\\n'",
            "            '            if gpu_slots[k] < max_gpu:\\n'",
            "            '                gpu_slots[k] += 1\\n'",
            "            '    out = {k: E - g for k, g in gpu_slots.items()}\\n'",
            "            '    vals = list(out.values())\\n'",
            "            '    print(f\" -- auto per-layer CPU split: {nL} layers, avg split={sum(vals)/nL:.1f}, range {min(vals)}..{max(vals)} (GPU slots {E-max(vals)}..{E-min(vals)}, total={sum(E-v for v in vals)})\", flush=True)\\n'",
            "            '    return out\\n\\n'",
            "            'def promote_tick(ip):'",
            "        )",
            "        p2 = '    rows, ps.decide_rows = ps.decide_rows, None\\n    if _PROMOTE_INTERVAL > 1 and (ps.head._split_step_count % _PROMOTE_INTERVAL) != 0:\\n        return\\n    _split_promote_decide(ps, rows)'",
            "        p3 = (",
            "            '        budget, split_k = cpu_budget(ip)\\n'",
            "            '        assert not (budget and split_k), _EXCLUSIVE\\n'",
            "            '        if split_k > 0 and comp == \"text\" and os.environ.get(\"EXL3_MOE_CPU_SPLIT_AUTO\", \"0\") != \"0\":\\n'",
            "            '            amap = getattr(ip, \"_auto_split_k_map\", None)\\n'",
            "            '            if amap is None:\\n'",
            "            '                amap = _auto_split_k_map(self.config, self.num_experts, split_k)\\n'",
            "            '                ip._auto_split_k_map = amap\\n'",
            "            '            if self.key in amap:\\n'",
            "            '                split_k = amap[self.key]\\n'",
            "            '        split_layers = int(os.environ.get(\"EXL3_MOE_CPU_SPLIT_LAYERS\", 0))'",
            "        )",
            "        patched = src.replace(a1, p1, 1).replace(a2, p2, 1).replace(a3, p3, 1)",
            "        p.write_text(patched, encoding='utf-8')",
            "        py_compile.compile(str(p), doraise=True)",
            "        print('[exllamav3] patched block_sparse_mlp_cpu.py (EXL3_MOE_CPU_SPLIT_AUTO + EXL3_MOE_CPU_PROMOTE_INTERVAL)', flush=True)",
            "PY",
            f"cat <<'EOF' > {shlex.quote(f'{target_dir}/run-tabby.sh')}",
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"DIR={shlex.quote(target_dir)}",
            "CONFIG=''; HOST='127.0.0.1'; PORT='5000'",
            "while [[ $# -gt 0 ]]; do",
            "  case \"$1\" in",
            "    --config) CONFIG=\"$2\"; shift 2 ;;",
            "    --host) HOST=\"$2\"; shift 2 ;;",
            "    --port) PORT=\"$2\"; shift 2 ;;",
            "    *) shift ;;",
            "  esac",
            "done",
            "if [[ -n \"$CONFIG\" ]]; then",
            "    ln -sfn \"$CONFIG\" \"$DIR/tabbyAPI/config.yml\"",
            "    \"$DIR/.venv/bin/python\" - \"$CONFIG\" <<'PY' || true",
            "import hashlib, json, os, shutil, sys, yaml",
            "cfg = yaml.safe_load(open(sys.argv[1])) or {}",
            "m = cfg.get('model') or {}",
            "mdir = os.path.abspath(os.path.join(m.get('model_dir', ''), m.get('model_name', '')))",
            "seed = os.path.join(mdir, 'expert_stats.json')",
            "if os.path.isfile(seed):",
            "    data = json.load(open(seed))",
            "    layers = data.get('layers') or {}",
            "    if layers:",
            "        n_exp = len(next(iter(layers.values())))",
            "        key = hashlib.sha1(f'{mdir}|{n_exp}'.encode()).hexdigest()[:16]",
            "        cache = os.environ.get('XDG_CACHE_HOME') or os.path.join(os.path.expanduser('~'), '.cache')",
            "        dst_dir = os.path.join(cache, 'exllamav3', 'expert_stats')",
            "        dst = os.path.join(dst_dir, key + '.json')",
            "        if not os.path.isfile(dst):",
            "            os.makedirs(dst_dir, exist_ok=True)",
            "            shutil.copyfile(seed, dst)",
            "            print(f'[exllamav3] seeded expert_stats from {seed} -> {dst}', flush=True)",
            "PY",
            "fi",
            "cd \"$DIR/tabbyAPI\"",
            "exec \"$DIR/.venv/bin/python\" main.py --host \"$HOST\" --port \"$PORT\"",
            "EOF",
            f"chmod +x {shlex.quote(f'{target_dir}/run-tabby.sh')}",
        ])
    elif engine.id == "basalt":
        models_arg = ";".join(sorted(set(m for m in basalt_models if m))) or "all"
        build_block = "\n".join([
            "if [[ \"$CACHE_HIT\" -eq 0 ]]; then",
            f"    mkdir -p {shlex.quote(target_dir)}",
            "    GLIBC_VER=$(ldd --version 2>/dev/null | awk 'NR==1 && match($0, /[0-9]+\\.[0-9]+$/) { print substr($0, RSTART, RLENGTH) }')",
            "    GLIBC_VER=${GLIBC_VER:-0.0}",
            "    USE_PREBUILT=$(python3 -c \"import sys; v=tuple(int(x) for x in sys.argv[1].split('.')); print(1 if v >= (2,38) else 0)\" \"$GLIBC_VER\")",
            "    if [[ \"$USE_PREBUILT\" -eq 1 ]]; then",
            "        REL_URL=$(curl -fsSL https://api.github.com/repos/jesdga95/basalt/releases/latest | python3 -c \"import json,sys; d=json.load(sys.stdin); print(next((a['browser_download_url'] for a in d.get('assets',[]) if 'linux-x64.tar.gz' in a['name']), ''))\")",
            "        if [[ -n \"$REL_URL\" ]]; then",
            "            echo \"[basalt] downloading prebuilt release $REL_URL\"",
            f"            curl -fsSL \"$REL_URL\" | tar -xz --strip-components=1 -C {shlex.quote(target_dir)}",
            "        fi",
            "    fi",
            f"    if [[ ! -x {shlex.quote(f'{target_dir}/bin/basalt')} ]]; then",
            f"        echo '[basalt] building from source with -DBASALT_MODELS={models_arg}'",
            f"        if [[ ! -d {shlex.quote(f'{remote_root}/src/basalt/.git')} ]]; then",
            f"            git clone --depth 1 {shlex.quote(engine.repo)} {shlex.quote(f'{remote_root}/src/basalt')}",
            "        fi",
            f"        cmake -S {shlex.quote(f'{remote_root}/src/basalt')} -B {shlex.quote(f'{remote_root}/src/basalt/build')} -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS={shlex.quote(models_arg)}",
            f"        cmake --build {shlex.quote(f'{remote_root}/src/basalt/build')} -j\"$(nproc)\"",
            f"        cp -a {shlex.quote(f'{remote_root}/src/basalt')}/{{bin,serve,tools,data,requirements.txt}} {shlex.quote(target_dir)}/",
            "    fi",
            f"    if [[ ! -d {shlex.quote(f'{target_dir}/.venv')} ]]; then",
            f"        uv venv --python 3.12 {shlex.quote(f'{target_dir}/.venv')}",
            f"        uv pip install --python {shlex.quote(f'{target_dir}/.venv/bin/python')} -r {shlex.quote(f'{target_dir}/requirements.txt')}",
            "    fi",
            "fi",
            f"cat <<'EOF' > {shlex.quote(f'{target_dir}/run-basalt.sh')}",
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"DIR={shlex.quote(target_dir)}",
            "cd \"$DIR\"",
            "exec \"$DIR/bin/basalt\" serve \"$@\"",
            "EOF",
            f"chmod +x {shlex.quote(f'{target_dir}/run-basalt.sh')}",
        ])
    elif engine.id == "maya":
        llama_commit = "3cf03257f219afbe7334045ff7c6a06ac68c627d"
        build_block = "\n".join([
            "if [[ \"$CACHE_HIT\" -eq 0 ]]; then",
            f"    if [[ ! -d {shlex.quote(f'{target_dir}/.git')} ]]; then",
            f"        git clone --depth 1 {shlex.quote(engine.repo)} {shlex.quote(target_dir)}",
            "    fi",
            f"    if [[ ! -d {shlex.quote(f'{target_dir}/.venv')} ]]; then",
            f"        uv venv --python 3.12 {shlex.quote(f'{target_dir}/.venv')}",
            "    fi",
            f"    uv pip install --python {shlex.quote(f'{target_dir}/.venv/bin/python')} "
            "numpy jinja2 regex pyyaml tqdm requests pillow psutil 'jsonschema>=4.18,<5' cmake ninja",
            f"    export PATH={shlex.quote(f'{target_dir}/.venv/bin')}:/usr/local/cuda/bin:\"$PATH\"",
            f"    LLAMA_DIR={shlex.quote(f'{target_dir}/third_party/llama.cpp')}",
            "    if [[ ! -f \"$LLAMA_DIR/ggml/CMakeLists.txt\" ]]; then",
            "        mkdir -p \"$LLAMA_DIR\"",
            f"        curl -fsSL https://github.com/ggml-org/llama.cpp/archive/{llama_commit}.tar.gz | tar -xz --strip-components=1 -C \"$LLAMA_DIR\"",
            "    fi",
            "    NVCC_BIN=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)",
            "    CUDA_ROOT=$(dirname \"$(dirname \"$NVCC_BIN\")\")",
            "    if [[ ! -f \"$CUDA_ROOT/include/cuda_profiler_api.h\" || ! -f \"$CUDA_ROOT/include/nvtx3/nvToolsExt.h\" ]]; then",
            f"        HDR_DIR={shlex.quote(f'{target_dir}/.cuda-headers')}",
            "        mkdir -p \"$HDR_DIR\"",
            f"        uv pip install --python {shlex.quote(f'{target_dir}/.venv/bin/python')} --target \"$HDR_DIR\" nvidia-cuda-profiler-api nvidia-nvtx >/dev/null 2>&1 || true",
            "        for inc in \"$HDR_DIR\"/nvidia/*/include; do",
            "            if [[ -d \"$inc\" ]]; then export CPATH=\"$inc${CPATH:+:$CPATH}\"; fi",
            "        done",
            "    fi",
            f"    {shlex.quote(f'{target_dir}/.venv/bin/cmake')} -S {shlex.quote(target_dir)} -B {shlex.quote(f'{target_dir}/build')} "
            f"-G Ninja -DCMAKE_MAKE_PROGRAM={shlex.quote(f'{target_dir}/.venv/bin/ninja')} "
            "-DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON "
            f"-DCMAKE_CUDA_ARCHITECTURES={shlex.quote(cc)} "
            "-DCMAKE_CUDA_COMPILER=\"$NVCC_BIN\" -DCUDAToolkit_ROOT=\"$CUDA_ROOT\" "
            "-DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=OFF -DMAYA_GGML_DIR=\"$LLAMA_DIR\"",
            f"    {shlex.quote(f'{target_dir}/.venv/bin/cmake')} --build {shlex.quote(f'{target_dir}/build')} --target maya -j\"$(nproc)\"",
            "fi",
            f"cat <<'EOF' > {shlex.quote(f'{target_dir}/run-maya.sh')}",
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"DIR={shlex.quote(target_dir)}",
            "CONFIG=''; HOST='127.0.0.1'; PORT='8080'",
            "while [[ $# -gt 0 ]]; do",
            "  case \"$1\" in",
            "    --config) CONFIG=\"$2\"; shift 2 ;;",
            "    --host) HOST=\"$2\"; shift 2 ;;",
            "    --port) PORT=\"$2\"; shift 2 ;;",
            "    *) shift ;;",
            "  esac",
            "done",
            "cd \"$DIR\"",
            "exec \"$DIR/.venv/bin/python\" -m serve.server --engine maya --config \"$CONFIG\" --host \"$HOST\" --port \"$PORT\"",
            "EOF",
            f"chmod +x {shlex.quote(f'{target_dir}/run-maya.sh')}",
        ])
    elif engine.id == "strata":
        build_block = "\n".join([
            "if [[ \"$CACHE_HIT\" -eq 0 ]]; then",
            f"    if [[ ! -d {shlex.quote(f'{target_dir}/.git')} ]]; then",
            f"        git clone --depth 1 {shlex.quote(engine.repo)} {shlex.quote(target_dir)}",
            "    fi",
            f"    cmake -S {shlex.quote(f'{target_dir}/engine')} -B {shlex.quote(f'{target_dir}/build')} -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES={shlex.quote(cc)}",
            f"    cmake --build {shlex.quote(f'{target_dir}/build')} --target strata -j\"$(nproc)\"",
            f"    if [[ ! -d {shlex.quote(f'{target_dir}/.venv')} ]]; then",
            f"        uv venv --python 3.12 {shlex.quote(f'{target_dir}/.venv')}",
            f"        if [[ -f {shlex.quote(f'{target_dir}/requirements.txt')} ]]; then",
            f"            uv pip install --python {shlex.quote(f'{target_dir}/.venv/bin/python')} -r {shlex.quote(f'{target_dir}/requirements.txt')}",
            "        fi",
            "    fi",
            "fi",
            f"cat <<'EOF' > {shlex.quote(f'{target_dir}/run-strata.sh')}",
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"DIR={shlex.quote(target_dir)}",
            "cd \"$DIR\"",
            "exec \"$DIR/.venv/bin/python\" -m serve.server --engine strata \"$@\"",
            "EOF",
            f"chmod +x {shlex.quote(f'{target_dir}/run-strata.sh')}",
        ])
    else:
        raise ManagerError(f"no installer recipe defined for engine {engine.id!r}")

    parts = [restore, no_build_guard, build_block, save]
    return "\n".join(p for p in parts if p)


MISTRAL_TEKKEN_CHAT_TEMPLATE = (
    "{{- bos_token -}}"
    "{%- set loop_messages = messages -%}"
    "{%- if loop_messages and loop_messages[0]['role'] == 'system' -%}"
    "{{- '[SYSTEM_PROMPT]' + loop_messages[0]['content'] + '[/SYSTEM_PROMPT]' -}}"
    "{%- set loop_messages = loop_messages[1:] -%}"
    "{%- endif -%}"
    "{%- for message in loop_messages -%}"
    "{%- if message['role'] == 'user' -%}"
    "{{- '[INST]' + message['content'] + '[/INST]' -}}"
    "{%- elif message['role'] == 'assistant' -%}"
    "{{- message['content'] + eos_token -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
)

KNOWN_TOKENIZER_OVERRIDES: dict[str, dict[str, str]] = {
    "benoitc42/nemochonk-flash-422b-exl3-mul1-3.5bpw": {
        "tokenizer.json": "https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw/resolve/main/tokenizer.json",
        "chat_template.jinja": "data:text/plain;base64," + base64.b64encode(MISTRAL_TEKKEN_CHAT_TEMPLATE.encode("utf-8")).decode("ascii"),
    },
}


KNOWN_ENGRAM_SHARDS: dict[str, tuple[str, tuple[str, ...]]] = {
    "Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw": (
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        ("model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"),
    ),
    "cglab-org/DeepSeek-V4.1-Flash-1214-EXL3-3.07bpw": (
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        ("model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"),
    ),
}


def _engram_download_snippet(engram_repo: str, files: tuple[str, ...], engram_dir: str, python_bin: str) -> str:
    py = shlex.quote(python_bin)
    return "\n".join([
        f"mkdir -p {shlex.quote(engram_dir)}",
        "export HF_XET_HIGH_PERFORMANCE=1",
        f"{py} - <<'PY'",
        "from huggingface_hub import hf_hub_download",
        f"for fname in {list(files)!r}:",
        f"    print(f'[engram] ensuring {engram_repo}/{{fname}} -> {engram_dir}', flush=True)",
        f"    hf_hub_download(repo_id={engram_repo!r}, filename=fname, local_dir={engram_dir!r})",
        "PY",
    ])


def model_prepare_script(
    target: ResolvedTarget,
    *,
    remote_root: str,
    gcs_bucket: str | None = None,
    gcs_workers: int = 24,
    gcs_stream: bool = False,
) -> str:
    """Return a bash script that acquires (and if needed converts) the target's weights."""
    models_dir = f"{remote_root}/models/{target.entry_name}"
    if target.engine.id == "mock":
        return "\n".join([
            f"mkdir -p {shlex.quote(models_dir)}",
            f"printf '{{\"model\": \"%s\"}}\\n' {shlex.quote(target.entry_name)} > {shlex.quote(f'{models_dir}/mock.json')}",
        ])

    overrides = KNOWN_TOKENIZER_OVERRIDES.get(target.variant.repo or "")
    engram_spec = KNOWN_ENGRAM_SHARDS.get(target.variant.repo or "")
    has_gdrive_folder = bool(target.variant.gdrive_folder_id)
    if gcs_stream and target.variant.format == "exl3" and (target.variant.repo or has_gdrive_folder):
        prefix_parts = []
        symlinks: dict[str, str] | None = None
        if engram_spec:
            engram_repo, engram_files = engram_spec
            engram_dir = f"{remote_root}/engram/{target.entry_name}"
            prefix_parts.append(
                _engram_download_snippet(engram_repo, engram_files, engram_dir, f"{remote_root}/.venv/bin/python")
            )
            symlinks = {f: f"{engram_dir}/{f}" for f in engram_files}
        if gcs_bucket and target.variant.repo:
            mount_script = remote_stream_fuse_mount_script(
                source="gcs",
                bucket=gcs_bucket,
                prefix=model_gcs_prefix(target.variant.repo),
                mountpoint=models_dir,
                remote_root=remote_root,
                overrides=overrides,
                symlinks=symlinks,
            )
        elif has_gdrive_folder and not target.variant.repo:
            mount_script = remote_stream_fuse_mount_script(
                source="gdrive",
                gdrive_folder_id=target.variant.gdrive_folder_id,
                mountpoint=models_dir,
                remote_root=remote_root,
                overrides=overrides,
                symlinks=symlinks,
            )
        else:
            mount_script = remote_stream_fuse_mount_script(
                source="hf",
                repo=target.variant.repo,
                revision=target.variant.revision or "main",
                mountpoint=models_dir,
                remote_root=remote_root,
                overrides=overrides,
                symlinks=symlinks,
            )
        return "\n".join([*prefix_parts, mount_script])

    repo = shlex.quote(target.variant.repo)
    rev = shlex.quote(target.variant.revision or "main")
    py = shlex.quote(f"{remote_root}/.venv/bin/python")
    lines = [
        f"mkdir -p {shlex.quote(models_dir)}",
        "export HF_XET_HIGH_PERFORMANCE=1",
    ]
    if target.variant.format == "exl3":
        if has_gdrive_folder and not target.variant.repo:
            lines += [
                f"{py} - <<'PY'",
                "import concurrent.futures, json, os, subprocess, time, urllib.parse, urllib.request",
                "from pathlib import Path",
                "tok = os.environ.get('GDRIVE_ACCESS_TOKEN', '')",
                "qp = os.environ.get('GDRIVE_QUOTA_PROJECT') or os.environ.get('LLMS_GCP_QUOTA_PROJECT', '')",
                "if not tok:",
                "    raise SystemExit('GDRIVE_ACCESS_TOKEN is required to pull Google Drive EXL3 model')",
                "hdrs = {'Authorization': f'Bearer {tok}'}",
                "if qp: hdrs['X-Goog-User-Project'] = qp",
                f"folder_id = {target.variant.gdrive_folder_id!r}",
                f"root = Path({models_dir!r})",
                "files = []",
                "pt = None",
                "while True:",
                "    qs = {'q': f\"'{folder_id}' in parents and trashed = false\", 'fields': 'files(id,name,size,mimeType),nextPageToken', 'pageSize': '200'}",
                "    if pt: qs['pageToken'] = pt",
                "    url = 'https://www.googleapis.com/drive/v3/files?' + urllib.parse.urlencode(qs)",
                "    data = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=hdrs), timeout=30).read())",
                "    for it in data.get('files') or []:",
                "        if it.get('mimeType') != 'application/vnd.google-apps.folder' and it.get('size') is not None:",
                "            files.append((it['id'], it['name'], int(it['size'])))",
                "    pt = data.get('nextPageToken')",
                "    if not pt: break",
                "def pull_one(item):",
                "    fid, name, sz = item",
                "    dst = root / name",
                "    if dst.is_file() and dst.stat().st_size == sz:",
                "        return",
                "    tmp = root / (name + '.part')",
                "    url = f'https://www.googleapis.com/drive/v3/files/{urllib.parse.quote(fid, safe=\"\")}?alt=media'",
                "    cmd = ['curl', '-fsSL', '--retry', '4', '--retry-delay', '2', '-H', f'Authorization: Bearer {tok}']",
                "    if qp: cmd += ['-H', f'X-Goog-User-Project: {qp}']",
                "    cmd += ['-o', str(tmp), url]",
                "    t0 = time.monotonic()",
                "    subprocess.run(cmd, check=True)",
                "    tmp.replace(dst)",
                "    rate = (sz / (1024**2)) / max(0.05, time.monotonic() - t0)",
                "    print(f'[gdrive-pull] {name} ({sz / (1024**3):.2f} GiB, {rate:.1f} MiB/s)', flush=True)",
                "with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:",
                "    list(ex.map(pull_one, files))",
                "total = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())",
                "print(f'[gdrive-pull] complete: {len(files)} files, {total / (1024**3):.2f} GiB', flush=True)",
                "PY",
            ]
        else:
            if gcs_bucket and target.variant.repo:
                pull_script = remote_gcs_pull_script(
                    gcs_bucket,
                    model_gcs_prefix(target.variant.repo),
                    models_dir,
                    workers=gcs_workers,
                    python_bin=f"{remote_root}/.venv/bin/python",
                )
                lines += [
                    "GCS_OK=0",
                    "if [[ -n \"${GCS_ACCESS_TOKEN:-}\" ]]; then",
                    "    set +e",
                    pull_script,
                    "    GCS_RC=$?",
                    "    set -e",
                    "    if [[ \"$GCS_RC\" -eq 0 ]]; then",
                    "        GCS_OK=1",
                    "    else",
                    "        echo \"[pull] GCS cache miss/incomplete (rc=$GCS_RC), falling back to Hugging Face\"",
                    "    fi",
                    "fi",
                    "if [[ \"$GCS_OK\" -eq 0 ]]; then",
                ]
            lines += [
                f"{py} - <<'PY'",
                "import os, threading, time",
                "from pathlib import Path",
                "from huggingface_hub import snapshot_download",
                f"root = Path({models_dir!r})",
                "stop = threading.Event()",
                "def monitor():",
                "    prev_b, prev_t = 0, time.monotonic()",
                "    while not stop.wait(10.0):",
                "        cur_b = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())",
                "        now = time.monotonic()",
                "        rate = (cur_b - prev_b) / max(0.1, now - prev_t) / (1024**2)",
                "        print(f'[pull] {cur_b / (1024**3):.2f} GiB on disk ({rate:.1f} MiB/s)', flush=True)",
                "        prev_b, prev_t = cur_b, now",
                "t = threading.Thread(target=monitor, daemon=True); t.start()",
                "try:",
                f"    snapshot_download(repo_id={target.variant.repo!r}, revision={target.variant.revision or 'main'!r}, local_dir={models_dir!r})",
                "finally:",
                "    stop.set()",
                "total = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())",
                "print(f'[pull] complete: {total / (1024**3):.2f} GiB', flush=True)",
                "PY",
            ]
            if gcs_bucket and target.variant.repo:
                lines.append("fi")
        if overrides:
            for rel, url in overrides.items():
                dest_override = f"{models_dir}/{rel.lstrip('/')}"
                if url.startswith("data:text/plain;base64,"):
                    b64 = url.split(",", 1)[1]
                    lines.append(
                        f"printf %s {shlex.quote(b64)} | base64 -d > {shlex.quote(dest_override)}.tmp && mv -f {shlex.quote(dest_override)}.tmp {shlex.quote(dest_override)}"
                    )
                else:
                    lines.append(
                        f"curl -fsSL {shlex.quote(url)} -o {shlex.quote(dest_override)}.tmp && mv -f {shlex.quote(dest_override)}.tmp {shlex.quote(dest_override)}"
                    )
    elif target.variant.format == "gguf":
        quant_filter = target.variant.file or target.variant.quant
        dest_gguf = f"{models_dir}/{target.variant.file or target.entry_name + '.gguf'}"
        lines += [
            f"{py} - <<'PY'",
            "import os",
            "from pathlib import Path",
            "from huggingface_hub import HfApi, hf_hub_download",
            "from llms.manager import resolve_source",
            "api = HfApi()",
            f"files = api.list_repo_files({target.variant.repo!r}, revision={target.variant.revision or 'main'!r})",
            f"plan = resolve_source({target.variant.repo!r}, files, quant={quant_filter!r}, file={target.variant.file!r}, no_mmproj=True)",
            "first = None",
            "downloaded = []",
            "for name in plan['files']:",
            f"    print(f'[pull] downloading {{name}}', flush=True)",
            f"    local = Path(hf_hub_download({target.variant.repo!r}, filename=name, revision={target.variant.revision or 'main'!r}, local_dir={models_dir!r}))",
            "    downloaded.append(local)",
            "    if name == plan['model_file']:",
            "        first = local",
            f"models_root = Path({models_dir!r})",
            "for local in downloaded:",
            "    flat = models_root / local.name",
            "    if local.resolve() != flat.resolve():",
            "        if flat.exists() or flat.is_symlink(): flat.unlink()",
            "        flat.symlink_to(local)",
            "if first:",
            "    (models_root / '.first_shard').write_text(str(models_root / first.name), encoding='utf-8')",
            f"link = Path({dest_gguf!r})",
            "if first and first.resolve() != link.resolve():",
            "    if link.exists() or link.is_symlink(): link.unlink()",
            "    link.symlink_to(first)",
            "PY",
        ]
        if target.engine.id == "maya":
            pack_dir = f"{models_dir}/pack"
            maya_dir = f"{remote_root}/engines/maya"
            lines += [
                f"if [[ ! -f {shlex.quote(f'{pack_dir}/native_experts.txt')} || ! -f {shlex.quote(f'{pack_dir}/index.txt')} ]]; then",
                f"    FIRST_SHARD=$(cat {shlex.quote(f'{models_dir}/.first_shard')})",
                "    echo \"[maya] indexing GGUF shards in place -> " + pack_dir + "\"",
                f"    MAYA_GGUF_PY={shlex.quote(f'{maya_dir}/third_party/llama.cpp/gguf-py')} "
                f"{shlex.quote(f'{maya_dir}/.venv/bin/python')} {shlex.quote(f'{maya_dir}/tools/iq_pack.py')} "
                f"--gguf \"$FIRST_SHARD\" --out {shlex.quote(pack_dir)} --compat-bf16",
                "fi",
            ]
        if target.needs_basalt_convert:
            basalt_out = f"{models_dir}/{target.entry_name}.basalt"
            lines += [
                f"if [[ ! -f {shlex.quote(basalt_out)} ]]; then",
                f"    {shlex.quote(f'{remote_root}/engines/basalt/.venv/bin/python')} "
                f"{shlex.quote(f'{remote_root}/engines/basalt/tools/convert/convert.py')} "
                f"--gguf {shlex.quote(dest_gguf)} --out {shlex.quote(basalt_out)}",
            ]
            if not target.keep_gguf_after_convert:
                lines.append(f"    find {shlex.quote(models_dir)} -name '*.gguf' -delete")
            lines.append("fi")
    elif target.variant.format == "basalt":
        basalt_out = f"{models_dir}/{target.entry_name}.basalt"
        lines += [
            f"{py} - <<'PY'",
            "from pathlib import Path",
            "from huggingface_hub import HfApi, hf_hub_download",
            "api = HfApi()",
            f"files = [f for f in api.list_repo_files({target.variant.repo!r}, revision={target.variant.revision or 'main'!r}) if f.endswith('.basalt')]",
            f"want = {target.variant.file!r} or next((f for f in files if {target.variant.quant!r}.lower() in f.lower()), files[0])",
            f"local = Path(hf_hub_download({target.variant.repo!r}, filename=want, revision={target.variant.revision or 'main'!r}, local_dir={models_dir!r}))",
            f"link = Path({basalt_out!r})",
            "if local.resolve() != link.resolve():",
            "    if link.exists() or link.is_symlink(): link.unlink()",
            "    link.symlink_to(local)",
            "PY",
        ]
    else:
        raise ManagerError(f"unsupported model format {target.variant.format!r} for {repo}@{rev}")

    return "\n".join(lines)
