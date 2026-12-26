#!/bin/bash
# build_kms620.sh: NVIDIA's modeset core compiled for macOS (libnvkms.a) from the work tree build_rm620.sh made, which
# already carries every patch in kexts/NVRM/patches. Same transform as RM, for macOS 15.0.
# Usage: build_kms620.sh <work dir> (the one build_rm620.sh filled).
set -euo pipefail
B=$(cd "${1:?work dir}" && pwd); V=${NV_VERSION:-620.70.06}
[ -f "$B/ogkm-$V/.nm-patches" ] || { echo "STOP: $B/ogkm-$V has no record of the patches applied to it; run build_rm620.sh in a new work dir"; exit 2; }
HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$B/ogkm-$V/src/nvidia-modeset" || exit 2
O=_out/Darwin_x86_64; mkdir -p "$O"
# the identity string is a make step (user@host and the date); write the shipped wording instead
printf '%s\n' 'const char  NV_KMS_ID[] = "nvidia id: NVIDIA UNIX Open Kernel Mode Setting Driver for x86_64 '"$V"' Release Build (NullMoth Systems)";' \
  'const char *const pNV_KMS_ID =  NV_KMS_ID + 11;' > "$O/g_nvid_string.c"
exec bash "$HERE/build/ogkm_archive.sh" "$B" kms
