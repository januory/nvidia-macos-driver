#!/bin/bash
# Run from src/nvidia or src/nvidia-modeset by build_{rm,kms}620.sh.
set -euo pipefail
B=${1:?work dir}
O=_out/Darwin_x86_64
case "$2" in
  rm)  lib=libnvkernel.a; prefix=; plan=make-n.txt ;;
  kms) lib=libnvkms.a; prefix=k; plan=kms-make-n.txt ;;
  *) exit 2 ;;
esac

# Make cannot see the Darwin flag changes below. Always regenerate the full plan,
# including osapi.c for rmcc.py, even when reusing a populated work tree.
rm -f "$O/$lib" "$O/$lib.tmp"
make -Bn TARGET_OS=Darwin TARGET_ARCH=x86_64 NV_VERBOSE=1 > "$B/$plan" 2>"$B/$plan.err" || { tail "$B/$plan.err"; exit 3; }
grep -E "^echo .*version\.h" "$B/$plan" > "$B/${prefix}pre.sh"
bash -e "$B/${prefix}pre.sh"
objs="$B/${prefix}objs.txt"
cmds="$B/${prefix}cmds"
mkdir -p "$O/.err" "$cmds"
python3 - "$B/$plan" "$O" "$objs" "$cmds" <<'PY'
import re, sys
from pathlib import Path

plan, out, manifest, cmds = map(Path, sys.argv[1:])
objects = set()
commands = []
for line in plan.read_text().splitlines():
    if " -c " not in line:
        continue
    cc, rest = line.split(" ", 1)
    tool = {"cc": "clang", "c++": "clang++"}[cc]
    # macOS exports neither the return thunk nor the indirect branch thunks.
    rest = re.sub(r"(?<!\S)-(?:mcmodel=kernel|fno-pic|m(?:function-return|indirect-branch)=thunk-extern)(?!\S)", "", rest)
    outputs = re.findall(r"(?:^|\s)-o\s+(\S+)", rest)
    if len(outputs) != 1 or Path(outputs[0]).parent != out or not outputs[0].endswith(".o") or outputs[0] in objects:
        sys.exit(f"STOP: unexpected or duplicate object output {outputs}")
    objects.add(outputs[0])
    commands.append(f"{tool} -arch x86_64 -mmacosx-version-min=15.0 -mkernel -DNV_DARWIN -fcf-protection=branch {rest}\n")
if not commands:
    sys.exit("STOP: no compile commands in make output")
# An obsolete object in _out must never enter the archive.
for obj in objects:
    Path(obj).unlink(missing_ok=True)
manifest.write_text("".join(o + "\n" for o in sorted(objects)))
(out / "compile_cmds.sh").write_text("".join(commands))
for i, command in enumerate(commands, 1):
    (cmds / f"{i}.sh").write_text(command)
PY
n=$(wc -l < "$objs" | tr -d " ")
echo "$lib compile commands: $n"
fails="$B/${prefix}fails.txt"
seq 1 "$n" | xargs -P "${JOBS:-6}" -I{} bash -c 'bash "$1/{}.sh" 2>"$2/.err/{}.txt" || echo "FAIL {}"' _ "$cmds" "$O" > "$fails"
if [ -s "$fails" ]; then
  head -5 "$fails"
  while read -r _ i; do
    grep -oE " -c [^ ]+" "$cmds/$i.sh" || true
    head -5 "$O/.err/$i.txt"
  done < <(head -3 "$fails")
  exit 5
fi
err="$B/${prefix}libtool.err"
xcrun libtool -static -o "$O/$lib.tmp" -filelist "$objs" 2>"$err" || { tail -5 "$err"; exit 4; }
left=$(strings -a "$O/$lib.tmp" | grep -ciE "$(id -un)|$(hostname -s)" || true)
[ "$left" = 0 ] || { echo "STOP: $left personal string(s) in $lib"; exit 6; }
mv "$O/$lib.tmp" "$O/$lib"
echo "$lib $(stat -f%z "$O/$lib") B from $n objects"
