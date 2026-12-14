#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
    echo "ERROR: DKMS install_tree/kernelver must not contain whitespace" >&2
    exit 1
fi

. "$(dirname "$0")/dma_retention_module.sh"
record_dma_retention_install "$1/updates/nvdriver"
