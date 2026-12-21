#!/usr/bin/env bash
# Local end-to-end verification of `llms colab up` / `status` / `logs` / `down`
# against a real Ubuntu container running OpenSSH (zero Colab compute units).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
REPO_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd -P)"

if command -v podman >/dev/null 2>&1; then
    RUNTIME="podman"
elif command -v docker >/dev/null 2>&1; then
    RUNTIME="docker"
else
    echo "error: podman or docker is required for local container E2E" >&2
    exit 1
fi

TMP_DIR="$(mktemp -d)"
CONTAINER_NAME="llms-colab-e2e-$$"
IMAGE_NAME="llms-colab-sim:local"

cleanup() {
    set +e
    uv run --directory "$REPO_DIR" --extra gguf llms --config-dir "$TMP_DIR/cfg" colab down -s e2e --keep-remote >/dev/null 2>&1 || true
    "$RUNTIME" rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

ssh-keygen -q -t ed25519 -N "" -f "$TMP_DIR/id_ed25519"
SSH_PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
LOCAL_PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"

echo "[e2e] building $IMAGE_NAME with $RUNTIME"
"$RUNTIME" build -q -t "$IMAGE_NAME" -f "$SCRIPT_DIR/Containerfile" "$SCRIPT_DIR" >/dev/null

echo "[e2e] starting container $CONTAINER_NAME (ssh=127.0.0.1:$SSH_PORT, tunnel=127.0.0.1:$LOCAL_PORT)"
"$RUNTIME" run -d --name "$CONTAINER_NAME" -p "127.0.0.1:${SSH_PORT}:22" \
    -v "$TMP_DIR/id_ed25519.pub:/root/.ssh/authorized_keys:ro" \
    "$IMAGE_NAME" >/dev/null

# Wait for sshd inside the container.
for _ in $(seq 1 30); do
    if ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes \
        -o ConnectTimeout=2 -p "$SSH_PORT" -i "$TMP_DIR/id_ed25519" root@127.0.0.1 true 2>/dev/null; then
        break
    fi
    sleep 0.3
done

# Pre-seed an existing endpoint to verify endpoints.json preservation.
mkdir -p "$TMP_DIR/cfg"
printf '{"taichi":{"name":"taichi","baseURL":"http://192.168.1.202:4096/v1"}}\n' > "$TMP_DIR/cfg/endpoints.json"

echo "[e2e] provisioning container via real llms colab up"
uv run --directory "$REPO_DIR" --extra gguf llms --config-dir "$TMP_DIR/cfg" colab up \
    tiny-smoke@mock \
    -s e2e \
    --ssh-target "root@127.0.0.1:${SSH_PORT}" \
    -i "$TMP_DIR/id_ed25519" \
    --local-port "$LOCAL_PORT" \
    --warm

echo "[e2e] verifying /v1/models and /v1/chat/completions through real SSH tunnel -> llama-swap -> mock engine"
python3 - "$LOCAL_PORT" "$TMP_DIR/cfg/endpoints.json" <<'PY'
import json, sys, urllib.request

port = int(sys.argv[1])
ep_path = sys.argv[2]

with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as resp:
    models = json.loads(resp.read().decode("utf-8"))
ids = [m["id"] for m in models["data"]]
assert "tiny-smoke" in ids, f"tiny-smoke missing from /v1/models: {ids}"

req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps({
        "model": "tiny-smoke",
        "messages": [{"role": "user", "content": "hello-g4"}],
    }).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=15) as resp:
    reply = json.loads(resp.read().decode("utf-8"))
content = reply["choices"][0]["message"]["content"]
assert content == "mock-ok:tiny-smoke:hello-g4", f"unexpected reply: {content!r}"

endpoints = json.loads(open(ep_path, encoding="utf-8").read())
assert "taichi" in endpoints, "existing endpoint was clobbered"
assert endpoints["colab-e2e"]["baseURL"] == f"http://127.0.0.1:{port}/v1"
print("[e2e] verified /v1/models, /v1/chat/completions, and endpoints.json")
PY

echo "[e2e] checking status and logs"
uv run --directory "$REPO_DIR" --extra gguf llms --config-dir "$TMP_DIR/cfg" colab status -s e2e
uv run --directory "$REPO_DIR" --extra gguf llms --config-dir "$TMP_DIR/cfg" colab logs -s e2e -n 20 \
    --ssh-target "root@127.0.0.1:${SSH_PORT}" -i "$TMP_DIR/id_ed25519" >/dev/null

echo "[e2e] tearing down session and verifying cleanup"
uv run --directory "$REPO_DIR" --extra gguf llms --config-dir "$TMP_DIR/cfg" colab down -s e2e \
    --ssh-target "root@127.0.0.1:${SSH_PORT}" -i "$TMP_DIR/id_ed25519"

python3 - "$TMP_DIR/cfg/endpoints.json" <<'PY'
import json, sys
endpoints = json.loads(open(sys.argv[1], encoding="utf-8").read())
assert "taichi" in endpoints, "taichi endpoint missing after teardown"
assert "colab-e2e" not in endpoints, "colab-e2e endpoint was not removed"
print("[e2e] PASS: full container provision -> serve -> tunnel -> teardown succeeded")
PY
