#!/bin/sh
set -eu

tool_path=$0
if [ -L "$tool_path" ]; then
    tool_path=$(readlink -f "$tool_path")
fi
tool_dir=$(dirname "$tool_path")
. "$tool_dir/dma_retention_module.sh"
mode=$1
if [ "$mode" = --staged ]; then
    shift
    module=$(dma_retention_pair_member "$tool_dir" nvidia_rs)
    retention_ko=$(dma_retention_pair_member "$tool_dir" nvidia_rs_dma_retention)
    verify_dma_retention_pair "$tool_dir" "${module##*/}" "${retention_ko##*/}"
else
    module=$1
    retention_ko="$(dirname "$module")/nvidia_rs_dma_retention.ko"
    shift
fi
prepare_dma_retention replace "$retention_ko"
if [ ! -d /sys/module/nvidia_rs_dma_retention ]; then
    insmod "$retention_ko"
fi
if [ "$mode" = --staged ]; then
    with_supported_nvdriver_args "$module" insmod "$module" "$@"
else
    exec insmod "$module" "$@"
fi
