#!/usr/bin/env python3
"""Reusing the RM/KMS work directory must not reintroduce Linux thunks."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("_out/Darwin_x86_64")


class Archives(unittest.TestCase):
    def test_reused_tree(self):
        for target, library in (("rm", "libnvkernel.a"), ("kms", "libnvkms.a")):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                out = work / OUT
                out.mkdir(parents=True)
                (work / "Makefile").write_text(f"""all: {OUT}/version.h {OUT}/current.o
{OUT}/version.h:
\techo '#define VERSION 1' > $@
{OUT}/current.o: current.c
\tcc -mfunction-return=thunk-extern -mindirect-branch=thunk-extern -c $< -o $@
""")
                source = work / "current.c"
                source.write_text("int current(void) { return 1; }\n")
                # Both a newer object and a leftover from a removed target.
                for obj in ("current.o", "obsolete.o"):
                    (out / obj).write_text("stale")
                cmd = ["bash", ROOT / "build/ogkm_archive.sh", work, target]
                subprocess.run(cmd, cwd=work, check=True)
                archive = out / library
                members = subprocess.check_output(["ar", "-t", archive], text=True)
                self.assertEqual([s for s in members.splitlines() if s.endswith(".o")], ["current.o"])
                commands = (out / "compile_cmds.sh").read_text()
                self.assertIn("-c current.c", commands)
                self.assertNotIn("thunk-extern", commands)

                source.write_text("#error intentional build failure\n")
                result = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
                self.assertEqual(result.returncode, 5, result)
                self.assertFalse(archive.exists())

    def test_link_imports(self):
        # Stand in for the SDK and the two large archives. Exercise the real
        # post-link checks and ensure a failed check publishes no bundle.
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            src = ROOT / "kexts/NVRM"
            (work / ".nm-patches").write_text("".join(p.name + "\n" for p in (src / "patches").glob("*.patch")))
            rm = work / "src/nvidia" / OUT
            rm.mkdir(parents=True)
            (rm / "compile_cmds.sh").write_text("true -DNV_DARWIN -c arch/nvalloc/unix/src/osapi.c -o osapi.o\n")
            (rm / "libnvkernel.a").touch()
            kms = work / "override.a"
            kms.touch()
            xcrun = work / "xcrun"
            xcrun.write_text("""#!/bin/bash
case "$1" in
    nm) echo "$IMPORT"; exit "$NM_STATUS" ;;
    clang|clang++) while [ "$#" -gt 1 ]; do
        if [ "$1" = -o ]; then touch "$2"; break; fi
        shift
    done ;;
esac
""")
            xcrun.chmod(0o755)
            out = work / "out"
            cmd = ["bash", ROOT / "build/build_nvrm.sh", src, work, out]
            env = dict(os.environ, PATH=str(work) + os.pathsep + os.environ["PATH"], KMS_ARCHIVE=str(kms))
            env.pop("NVRM_PRISTINE_OGKM", None)
            for symbol, status in [("_IOFree", 0), ("___x86_return_thunk", 0),
                                   ("___x86_indirect_thunk_rax", 0), ("_IOFree", 1)]:
                with self.subTest(symbol=symbol, status=status):
                    result = subprocess.run(cmd, env=dict(env, IMPORT=symbol, NM_STATUS=str(status)),
                                            capture_output=True, text=True)
                    if symbol == "_IOFree" and not status:
                        self.assertEqual(result.returncode, 0, result)
                        self.assertTrue((out / "NVRM.kext/Contents/MacOS/NVRM").is_file())
                    else:
                        self.assertNotEqual(result.returncode, 0, result)
                        self.assertIn("cannot read NVRM imports" if status else symbol, result.stdout)
                        self.assertFalse((out / "NVRM.kext").exists())


if __name__ == "__main__":
    unittest.main()
