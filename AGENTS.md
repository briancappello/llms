# AGENTS.md

Instructions for coding agents working in `llms`.

## Radiance: Single Canonical Install (`taichi`)

There must be **exactly one** Radiance install on `taichi`, always at `/opt/radiance` (with `/run/current-system/sw/bin/radiance` on `PATH` pointing to the same Nix store derivation).

- **Source of truth:** `~/dev/homelab-estate/hosts/taichi/flake.nix` (`inputs.radiance.url`) built via `~/dev/ournix/pkgs/radiance.nix`.
- **Forbidden:**
  - Do **not** build or serve from ad-hoc Radiance trees (`~/dev/radiance/build-nixos`, `/tmp/radiance-*`, `~/opt/radiance`).
  - Do **not** set per-engine `RADIANCE_PREFIX` or `RADIANCE_HOME` overrides in `~/.config/llms/settings.json` (other than `/opt/radiance` and `/opt/radiance/share/radiance`).
  - Do **not** set `radiance-home:` inside `~/.config/llms/radiance/*.yaml`.
- **Enforcement:**
  - `~/.config/llms/radiance/run-radiance` fails closed on non-canonical `RADIANCE_PREFIX`, `RADIANCE_HOME`, or YAML `radiance-home:`.
  - `llms doctor` runs a required `radiance-consistency` check enforcing these invariants across `settings.json` and model YAMLs.
  - `bin/verify-radiance` (`make verify-radiance`) validates binary integrity (`ldd`), `PATH` parity, config invariants, `--check`, and offline `debug-graph: true` for **every** registered `run-radiance` model (zero VRAM allocation; safe while another model serves).

## Required Radiance Upgrade Workflow

Never switch `/opt/radiance` without verifying every registered model against the new derivation first:

```bash
# 1. Update inputs.radiance.url in ~/dev/homelab-estate/hosts/taichi/flake.nix
cd ~/dev/homelab-estate/hosts/taichi
nix flake update radiance

# 2. Pre-build the new Radiance derivation (no sudo required)
OUT=$(nix build --no-link --print-out-paths .#nixosConfigurations.taichi.config.services.radiance.package)

# 3. Gate ALL registered llms Radiance models BEFORE switching
~/dev/llms/bin/verify-radiance --prefix "$OUT"

# 4. Only if all models PASS, switch NixOS atomically
nixos-rebuild switch --sudo --flake ~/dev/homelab-estate/hosts/taichi#taichi

# 5. Re-verify the live canonical install
~/dev/llms/bin/verify-radiance && llms doctor
```
