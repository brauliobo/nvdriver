#!/bin/sh
set -eu

tool_dir=$(dirname "$0")
. "$tool_dir/dma_retention_module.sh"
if [ "$1" = --staged ]; then
    shift
    verify_dma_retention_pair "$tool_dir"
    module=$tool_dir/nvidia_rs.ko
else
    module=$1
    shift
fi
retention_ko="$(dirname "$module")/nvidia_rs_dma_retention.ko"
prepare_dma_retention replace "$retention_ko"
if [ ! -d /sys/module/nvidia_rs_dma_retention ]; then
    insmod "$retention_ko"
fi
exec insmod "$module" "$@"
