#!/bin/sh
set -eu
TASK_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
TASK_OUT="$TASK_ROOT/target/kernel-host"
mkdir -p "$TASK_OUT"
cd "$TASK_ROOT"
if [ -z "${RUSTC:-}" ]; then
    if command -v rustc >/dev/null 2>&1; then
        RUSTC=$(command -v rustc)
    elif [ -n "${CARGO_HOME:-}" ] && [ -x "${CARGO_HOME}/bin/rustc" ]; then
        RUSTC="${CARGO_HOME}/bin/rustc"
    elif [ -x "$HOME/.cargo/bin/rustc" ]; then
        RUSTC="$HOME/.cargo/bin/rustc"
    else
        echo "error: rustc not found (set RUSTC or CARGO_HOME, or add rustc to PATH)" >&2
        exit 1
    fi
fi
"$RUSTC" --edition=2024 --crate-name nv_rs_abi --crate-type=rlib -C panic=abort src/common/abi/src/lib.rs -o "$TASK_OUT/libnv_rs_abi.rlib"
"$RUSTC" --edition=2024 --crate-name nv_rs_core --crate-type=rlib -C panic=abort src/nvidia/src/lib.rs --extern nv_rs_abi="$TASK_OUT/libnv_rs_abi.rlib" -o "$TASK_OUT/libnv_rs_core.rlib"
"$RUSTC" --edition=2024 --crate-name nv_rs_kernel --crate-type=staticlib -C panic=abort --cfg 'feature="host"' src/nvidia/kernel/lib.rs --extern nv_rs_abi="$TASK_OUT/libnv_rs_abi.rlib" --extern nv_rs_core="$TASK_OUT/libnv_rs_core.rlib" -L dependency="$TASK_OUT" -o "$TASK_OUT/libnv_rs_kernel.a"
cc -std=c11 -Wall -Wextra -Werror -Wl,--gc-sections src/nvidia/kernel/host-fixtures.c "$TASK_OUT/libnv_rs_kernel.a" -lpthread -ldl -lm -o "$TASK_OUT/host-fixtures"
"$TASK_OUT/host-fixtures"
"$RUSTC" --edition=2024 --crate-name nv_rs_abi --crate-type=rlib src/common/abi/src/lib.rs -o "$TASK_OUT/libnv_rs_abi_test.rlib"
"$RUSTC" --edition=2024 --crate-name nv_rs_core --crate-type=rlib src/nvidia/src/lib.rs --extern nv_rs_abi="$TASK_OUT/libnv_rs_abi_test.rlib" -o "$TASK_OUT/libnv_rs_core_test.rlib"
"$RUSTC" --edition=2024 --test --crate-name nv_rs_kernel_tests --cfg 'feature="host"' src/nvidia/kernel/lib.rs --extern nv_rs_abi="$TASK_OUT/libnv_rs_abi_test.rlib" --extern nv_rs_core="$TASK_OUT/libnv_rs_core_test.rlib" -L dependency="$TASK_OUT" -C link-arg=-Wl,--gc-sections -o "$TASK_OUT/nv_rs_kernel_tests"
"$TASK_OUT/nv_rs_kernel_tests" --test-threads=1 semsurf_irq_host_tests:: rmapi_engine::tests::live_engine_
