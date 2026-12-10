#!/bin/sh
set -eu

module=$1
shift
if [ ! -d /sys/module/nvidia_rs_dma_retention ]; then
    insmod "$(dirname "$module")/nvidia_rs_dma_retention.ko"
fi
exec insmod "$module" "$@"
