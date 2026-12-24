"""Reproducible release builder. Output goes outside the source directory."""
import hashlib
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
NAME = "Paper1-Replay-v1.0.0"
FILES = set("""
README.md SOURCES.md PROTOCOL.md PLAN.md REPORT.md LICENSE CITATION.cff
audit.py package.py tests.py cases.py check_replay.py compare.py table4.py
run.sh provenance.py requirements.lock patches/tau2-bench.patch patches/Sierra-LICENSE
data/outcomes.csv data/tasks.json data/reference.json results/table4.json
""".split())
for mode in ("smoke", "full", "replay"):
    files = ("cases.json replay.json quickstart.txt tests.txt" if mode == "replay"
             else "episodes.jsonl mismatches.csv summary.json")
    FILES.update("results/"+mode+"/"+f for f in (files+" environment.json").split())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def manifest(root):
    return "".join(f"{sha((root/f).read_bytes())}  {f}\n" for f in sorted(FILES)).encode()


def build(out):
    if ROOT in [out, *out.parents]:
        raise ValueError("choose a directory outside the package")
    out.mkdir(exist_ok=True, parents=True)
    archive = out/(NAME+".zip")
    with zipfile.ZipFile(archive,"x") as z:
        for f in sorted(FILES|{"SHA256SUMS"}):
            data = manifest(ROOT) if f=="SHA256SUMS" else (ROOT/f).read_bytes()
            if (ROOT/f).is_symlink() or any(t in data for t in
                    (b"/Us"+b"ers/",b"/pri"+b"vate/tmp/",b"/ho"+b"me/",b"BEGIN PRI"+b"VATE KEY")):
                raise ValueError(f)
            item = zipfile.ZipInfo(NAME+"/"+f)
            item.create_system = 3
            item.external_attr = (0o100755 if f=="run.sh" else 0o100644)<<16
            z.writestr(item,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    line = f"{sha(archive.read_bytes())}  {archive.name}\n"
    archive.with_suffix(".zip.sha256").write_text(line)
    print(line,end="")


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
