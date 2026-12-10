#!/bin/sh
set -eu
TASK_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$TASK_ROOT"
TASK_OUT="$TASK_ROOT/target/pci-bridge"
mkdir -p "$TASK_OUT"
if [ -z "${RUSTC:-}" ]; then
    if RUSTC=$(command -v rustc 2>/dev/null); then
        :
    elif [ -n "${CARGO_HOME:-}" ] && [ -x "$CARGO_HOME/bin/rustc" ]; then
        RUSTC="$CARGO_HOME/bin/rustc"
    else
        RUSTC="$HOME/.cargo/bin/rustc"
    fi
fi
# A GPU BAR is found by nv_rs_pci_bar_index(), never by a fixed resource number: a 64-bit BAR0 moves
# BAR1 to resource 2 and BAR3 to resource 4 (RTX PRO 6000 Blackwell Server Edition).
if grep -nE 'pci_resource_(start|len|flags|end)\([^,()]+, *[13]\)|pci_iomap(_wc|_range)?\([^,()]+, *[13] *,|resource\[[13]\]|\{ *1, *3 *\}' kernel-open/nvidia/*.c kernel-open/nvidia/*.h; then
    echo "fixed BAR1/BAR3 resource number above: use nv_rs_pci_bar_index()" >&2
    exit 1
fi
sed -n '/^void nv_rs_gpu_owner_remove(/,/^}/p' kernel-open/nvidia/gpu_owner.c > "$TASK_OUT/owner_remove.inc"
cc -std=c11 -Wall -Wextra -Werror -I src/nvidia/kernel -I "$TASK_OUT" src/nvidia/kernel/pci-fixtures.c -o "$TASK_OUT/c-fixture"
"$TASK_OUT/c-fixture"
sed -n '/^static pci_ers_result_t nv_rs_aer_error_detected(/,/^static void nv_rs_aer_resume(/{ /^static void nv_rs_aer_resume(/!p; }' \
    kernel-open/nvidia/pci_driver.c > "$TASK_OUT/aer_callbacks.inc"
cc -std=c11 -Wall -Wextra -Werror -I kernel-open/nvidia -I "$TASK_OUT" \
    tests/pci-mock/aer_recovery_fixture.c -o "$TASK_OUT/aer-recovery-fixture"
"$TASK_OUT/aer-recovery-fixture"
cc -std=c11 -Wall -Wextra -Werror -DNV_RS_HAVE_VIDEO_IS_PRIMARY_DEVICE -DCONFIG_VIDEO=1 -I src/nvidia/kernel tests/pci-mock/rebar_fixture.c -o "$TASK_OUT/rebar-fixture-video"
"$TASK_OUT/rebar-fixture-video"
cc -std=c11 -Wall -Wextra -Werror -DNV_RS_HAVE_VIDEO_IS_PRIMARY_DEVICE -I src/nvidia/kernel tests/pci-mock/rebar_fixture.c -o "$TASK_OUT/rebar-fixture-vga"
"$TASK_OUT/rebar-fixture-vga"
cc -std=c11 -Wall -Wextra -Werror -I kernel-open/nvidia tests/platform-mock/platform_fixture.c -o "$TASK_OUT/platform-fixture"
"$TASK_OUT/platform-fixture"
cc -fPIC -std=c11 -Wall -Wextra -Werror -I src/nvidia/kernel -c tests/pci-mock/ffi.c -o "$TASK_OUT/c-adapter.o"
"$RUSTC" --edition=2024 --crate-name nv_rs_abi --crate-type=rlib src/common/abi/src/lib.rs -o "$TASK_OUT/libnv_rs_abi.rlib"
"$RUSTC" --edition=2024 --crate-name nv_rs_core --crate-type=rlib src/nvidia/src/lib.rs --extern nv_rs_abi="$TASK_OUT/libnv_rs_abi.rlib" -o "$TASK_OUT/libnv_rs_core.rlib"
"$RUSTC" --edition=2024 --test --crate-name nv_pci_bridge tests/pci-mock/ffi.rs --extern nv_rs_core="$TASK_OUT/libnv_rs_core.rlib" --extern nv_rs_abi="$TASK_OUT/libnv_rs_abi.rlib" -L dependency="$TASK_OUT" -C link-arg="$TASK_OUT/c-adapter.o" -o "$TASK_OUT/rust-fixture"
"$TASK_OUT/rust-fixture"
