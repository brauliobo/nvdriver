#!/bin/sh
set -eu

. "$(dirname "$0")/dma_retention_module.sh"
record_dma_retention_install "$1/updates/nvdriver"
