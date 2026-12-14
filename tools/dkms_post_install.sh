#!/bin/sh
set -eu

if [ "$#" -ne 2 ]; then
    echo "ERROR: DKMS install_tree/kernelver/destination must not contain whitespace" >&2
    exit 1
fi

kernel_dir=$1
module_dir=$kernel_dir$2
tool_dir=$(dirname "$0")
. "$tool_dir/dma_retention_module.sh"

module=$(dma_retention_pair_member "$module_dir" nvidia_rs)
retention=$(dma_retention_pair_member "$module_dir" nvidia_rs_dma_retention)
entry_dir=$kernel_dir/updates/nvdriver

record=$(mktemp "$module_dir/.dma-retention-pair.XXXXXX")
trap 'rm -f "$record"' EXIT
dma_retention_pair_hashes "$module_dir" "${module##*/}" "${retention##*/}" > "$record"
chmod 0644 "$record"
install -m 0644 "$tool_dir/load_nvdriver_module.sh" "$tool_dir/dma_retention_module.sh" "$module_dir/"
mv -f "$record" "$module_dir/dma-retention-pair.sha256"

if [ "$entry_dir" != "$module_dir" ]; then
    install -d -m 0755 "$entry_dir"
    ln -srfT "$module_dir/load_nvdriver_module.sh" "$entry_dir/load_nvdriver_module.sh"
fi
