#!/bin/sh
set -eu

. "$(dirname "$0")/dma_retention_module.sh"
module=$1
shift
retention_ko="$(dirname "$module")/nvidia_rs_dma_retention.ko"
unload_mismatched_dma_retention "$retention_ko"
if [ ! -d /sys/module/nvidia_rs_dma_retention ]; then
    insmod "$retention_ko"
fi
exec insmod "$module" "$@"
