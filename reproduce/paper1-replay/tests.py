"""Semantic mutation tests. Regenerate the manifest for every negative fixture."""
import sys
sys.dont_write_bytecode = True
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from audit import ROOT, audit, grade, integrity, manifest, parse, read, require
from package import FILES


def reject(fn, name):
    try:
        fn()
    except (ValueError,TypeError,KeyError,FileNotFoundError):
        print("Rejected",name)
    else:
        raise RuntimeError("accepted "+name)


def mutate(name, file, edit):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for f in FILES:
            (root/f).parent.mkdir(parents=True,exist_ok=True)
            (root/f).write_bytes((ROOT/f).read_bytes())
        p = root/file
        if file.endswith(".json"):
            obj = read(p)
            edit(obj)
            p.write_text(json.dumps(obj))
        else:
            edit(p)
        (root/"SHA256SUMS").write_bytes(manifest(root))
        integrity(root)
        reject(lambda:audit(root),name)


def records(change):
    def edit(p):
        rows = [parse(x) for x in p.read_text().splitlines()]
        change(rows)
        p.write_text("".join(json.dumps(r)+"\n" for r in rows))
    return edit


def wrong_targets(path):
    # Make every DB and total pass a failure, including the reported totals.
    root = path.parents[2]
    summary = read(path.parent/"summary.json")
    spec = read(root/"data/reference.json")
    rows = [parse(x) for x in path.read_text().splitlines()]
    for r in rows:
        for m in "ABCDS":
            if "error" not in r[m]:
                r[m].update(gold=["f"*64,None],db=0.0,total=0.0)
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    for field in ("db","total"):
        for m in "ABCD":
            summary[m+"_"+field]=0
        summary[field+"_11"]=0
        summary[field+"_00"]=len(rows)
    spec["smoke"]=summary
    (path.parent/"summary.json").write_text(json.dumps(summary))
    (root/"data/reference.json").write_text(json.dumps(spec))


if __name__=="__main__":
    audit(ROOT)
    replay = "results/replay/replay.json"
    cases = "results/replay/cases.json"
    smoke = "results/smoke/episodes.jsonl"
    rows = [parse(s) for s in (ROOT/"results/full/episodes.jsonl").read_text().splitlines()]
    for match in (True,False):
        r = next(r for r in rows if (r["D"]["replay"]==r["D"]["gold"])==match)
        grade(r,"D")
        require(r["D"]["db"]==float(match),"gold match")
    grade(next(r for r in rows if "error" in r["S"]),"S")
    mutate("baseline solved zero",replay,lambda d:d["quickstart"]["baseline"].update(solved=0))
    mutate("committed step unchanged",cases,lambda d:d["reply_lost"]["steps"][0].update(changed=False))
    mutate("four fake names",replay,lambda d:d.update(tests=["fake"]*4))
    mutate("false negative result",replay,lambda d:d["rejected"][0].update(exception="passed"))
    mutate("impossible order",cases,lambda d:d["retry_suppressed"]["steps"].reverse())
    mutate("boolean count",cases,lambda d:d["reply_lost"].update(attempts=True))
    mutate("missing trial","data/outcomes.csv",lambda p:p.write_bytes(p.read_bytes().split(b"\n",2)[0]+b"\n"+p.read_bytes().split(b"\n",2)[2]))
    mutate("duplicate trial","data/outcomes.csv",lambda p:p.write_bytes(p.read_bytes()+p.read_bytes().splitlines()[1]+b"\n"))
    mutate("missing episode",smoke,records(lambda r:r.pop()))
    mutate("duplicate ID",smoke,records(lambda r:r[0].update(identity=r[1]["identity"])))
    mutate("altered hash",smoke,records(lambda r:r[0]["D"].update(replay=["0"*64,None])))
    mutate("missing user hash",smoke,records(lambda r:r[0]["live"].pop()))
    mutate("contradictory flag",smoke,records(lambda r:r[0]["B"].update(divergence=True)))
    mutate("wrong summary","results/full/summary.json",lambda d:d.update(exposed=421))
    mutate("replaced reference and consistent smoke totals",smoke,wrong_targets)
    mutate("duplicate key",replay.replace("replay.json","tests.txt"),
           lambda p:(p.parent/"replay.json").write_text('{"tests":[],'+(p.parent/"replay.json").read_text()[1:]))
    with TemporaryDirectory() as tmp:
        reject(lambda:audit(ROOT,("smoke",Path(tmp))),"empty fresh run")
    print("PASS positive and negative controls")
