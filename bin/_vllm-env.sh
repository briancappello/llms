#!/usr/bin/env bash
# Shared environment helpers for wheel-based ROCm vLLM scripts.

# Print the colon-separated library directories shipped by the venv's
# rocm-sdk wheels so they take precedence over host loader fallbacks
# such as NixOS nix-ld.
vllm_wheel_library_path() {
    local venv="$1"
    local old_nullglob
    old_nullglob="$(shopt -p nullglob || true)"
    shopt -s nullglob

    local -a dirs=()
    local d existing seen
    for d in \
        "$venv"/lib/python*/site-packages/_rocm_sdk_core/lib \
        "$venv"/lib/python*/site-packages/_rocm_sdk_libraries/lib \
        "$venv"/lib/python*/site-packages/_rocm_sdk_*/lib; do
        [[ -d "$d" ]] || continue
        seen=0
        for existing in "${dirs[@]+"${dirs[@]}"}"; do
            if [[ "$existing" == "$d" ]]; then
                seen=1
                break
            fi
        done
        ((seen)) || dirs+=("$d")
    done

    if [[ -n "$old_nullglob" ]]; then
        eval "$old_nullglob"
    else
        shopt -u nullglob
    fi

    if ((${#dirs[@]} > 0)); then
        local IFS=':'
        printf '%s\n' "${dirs[*]}"
    fi
}

# Configure LD_LIBRARY_PATH and PATH for a VLLM_INSTALL=wheel runtime.
# Replaces (never appends) any inherited LD_LIBRARY_PATH so host ROCm
# paths cannot leak in, and keeps LD_LIBRARY_PATH ahead of NixOS nix-ld.
configure_vllm_wheel_env() {
    local venv="$1"
    local wheel_lib_path
    wheel_lib_path="$(vllm_wheel_library_path "$venv")"
    if [[ -n "$wheel_lib_path" ]]; then
        export LD_LIBRARY_PATH="$wheel_lib_path"
    else
        unset LD_LIBRARY_PATH
    fi
    export PATH="$venv/bin:$PATH"
}
