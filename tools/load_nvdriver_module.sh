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
    pair_dir=$(mktemp -d "${TMPDIR:-/tmp}/nvdriver-pair.XXXXXX")
    trap 'rm -rf "$pair_dir"' EXIT
    copy_verified_dma_retention_pair "$tool_dir" "$pair_dir" "${module##*/}" "${retention_ko##*/}"
    module=$pair_dir/${module##*/}
    retention_ko=$pair_dir/${retention_ko##*/}
else
    module=$1
    retention_ko="$(dirname "$module")/nvidia_rs_dma_retention.ko"
    shift
fi
if [ "$mode" = --staged ]; then
    load_dma_retention_pair "$retention_ko" with_supported_nvdriver_args "$module" insmod "$module" "$@"
else
    load_dma_retention_pair "$retention_ko" insmod "$module" "$@"
fi
