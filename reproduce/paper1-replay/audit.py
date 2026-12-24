"""Offline verification. No imports from the benchmark or the analysis under test."""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import itertools
import json
import re
from pathlib import Path
from package import FILES, ROOT, manifest, sha

SPEC_SHA = "bf2cee326272d86a289843e77fc7a663097db219970c2416b4091bba65db9f11"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",",":"))


def equal(a,b,label):
    require(canonical(a)==canonical(b),label)


def unique(pairs):
    d = dict(pairs)
    require(len(d)==len(pairs),"duplicate JSON key")
    return d


def parse(s):
    return json.loads(s,object_pairs_hook=unique)


def read(path):
    return parse(path.read_text())


def integrity(root):
    files = {str(p.relative_to(root)) for p in root.rglob("*") if not p.is_dir()
             and "__pycache__" not in p.parts}
    require(files == FILES|{"SHA256SUMS"}, "file inventory")
    require(not any(p.is_symlink() for p in root.rglob("*")), "symlink")
    require((root/"SHA256SUMS").read_bytes()==manifest(root), "manifest")


def paper(root,spec):
    panel = {}
    with (root/"data/outcomes.csv").open(newline="") as f:
        reader = csv.reader(f,strict=True)
        require(next(reader)==["model","task","trial","condition","passed"],"columns")
        for model,task,trial,arm,value in reader:
            key = model,task,trial,arm
            require(key not in panel and value in ("0","1"),"duplicate or invalid observation")
            panel[key] = int(value)
    arms = ["retry","safe_retry"]
    pairs = list(itertools.product([f"task-{i:02}" for i in range(1,31)],"12345"))
    expected = {(m,t,i,c) for m in spec["paper"] for t,i in pairs for c in arms}
    require(set(panel)==expected and len(panel)==1200,"Table 4 grid")
    report = {}
    for m,targets in spec["paper"].items():
        a,b = [[panel[m,t,i,c] for t,i in pairs] for c in arms]
        gains = sum(y>x for x,y in zip(a,b))
        losses = sum(y<x for x,y in zip(a,b))
        equal([sum(a),sum(b),gains,losses,round(sum(a)*100/150),round(sum(b)*100/150)],
              targets,m)
        report[m] = dict(pairs=150,missing_rows=0,gains=gains,losses=losses,
                         difference_pp=round((sum(b)-sum(a))*100/150,3))
        for c,values in zip(arms,[a,b]):
            report[m][c] = dict(passed=sum(values),n=150,missing=[])
    equal(read(root/"results/table4.json"),report,"Table 4 report")
    require(sha((root/"data/outcomes.csv").read_bytes())==spec["csv"],"archived observations")


def replay(folder,spec):
    rows = read(folder/"cases.json")
    initial,final = spec["order"]
    events = {"never_committed":["transient"],"reply_lost":["lost_response"],
              "retry_suppressed":["lost_response","dedup"]}
    require(set(rows)==set(events),"forced cases")
    for name,kinds in events.items():
        before = initial
        steps,log = [],[]
        for i,kind in enumerate(kinds):
            after = final if kind=="lost_response" else before
            status = "pending" if after==initial else "cancelled"
            steps.append(dict(call=i,before=before,after=after,changed=before!=after,
                              status=status,error=kind!="dedup"))
            log.append(dict(call=i,kind=kind,tool="cancel_pending_order"))
            before = after
        state = dict(status=status,hash=after)
        equal(rows[name],dict(initial=initial,actual=state,replayed=state,events=log,
              attempts=len(kinds),steps=steps,distinct_effects=int(initial!=after),differences=[]),name)
    lines = [x for x in (folder/"quickstart.txt").read_text().splitlines() if x.strip()]
    require(len(lines)==4 and lines[0].startswith("tau2-bench airline, 30 tasks,"),"quickstart format")
    quick = {}
    for line in lines[1:3]:
        match = re.fullmatch(r"(baseline|idempotent) +tasks correct (\d+)/(\d+) +lost responses +(\d+) +deduplicated writes +(\d+) +replay matched live (\d+)/(\d+)",line)
        require(match is not None,"quickstart row")
        name,*nums = match.groups()
        solved,n,lost,dedup,matched,total = map(int,nums)
        require(total==n==matched==30 and name not in quick,"quickstart tasks")
        quick[name] = dict(solved=solved,tasks=n,lost=lost,dedup=dedup,matched=matched)
    equal(quick,spec["quick"],"quickstart reference")
    names = (folder/"tests.txt").read_text().splitlines()
    equal(names,spec["tests"],"repository tests")
    from cases import negative_checks
    equal(negative_checks(rows),spec["negative"],"executed negative checks")
    report = read(folder/"replay.json")
    equal(report,dict(quickstart=quick,tests=names,rejected=spec["negative"]),"replay report")


def hashpair(pair):
    require(type(pair) is list and len(pair)==2 and re.fullmatch("[0-9a-f]{64}",pair[0])
            and pair[1] is None,"main/user hash pair")


def grade(row,m):
    c = row["C"]
    if m=="S" and c["strict_error"]:
        equal(row[m],{"error":"ValueError: tool response mismatch"},"ungraded strict error")
        return
    g = row[m]
    gold = row["A"]["gold"]
    state = row["live"] if m in "AB" else c["replay"]
    if m=="S":
        state = row["D"]["replay"]
    differs = state!=row["live"]
    fail = m=="C" and c["strict_error"] is True
    db = float((row["live"] if m in "BC" else state)==gold)
    equal(g,dict(gold=gold,replay=state,db=db,total=db,strict_error=fail,fallback=fail,
                 divergence=(fail or differs) if m in "BC" else None,hash_difference=differs,
                 live_supplied=m in "BC",ordinary=m in "CDS",strict=m!="D"),"grade "+m)


def diagnostic(folder,mode,spec):
    grid = set()
    for domain,ids in spec["tasks"].items():
        grid.update(itertools.product([domain],ids[:1 if mode=="smoke" else 25],
                    ["baseline","idempotent"],["uniform","bursty"],[1] if mode=="smoke" else [1,2,3]))
    require(len(grid)==(8 if mode=="smoke" else 600),"reference grid")
    index = {}
    for line in (folder/"episodes.jsonl").read_text().splitlines():
        row = parse(line)
        key = tuple(row["identity"])
        require(key in grid and key not in index and type(key[-1]) is int,"episode identity")
        index[key] = row
        for p in (row["live"],row["A"]["gold"],row["C"]["replay"]):
            hashpair(p)
        for m in "ABCDS":
            grade(row,m)
        require(type(row["attempts"]) is int and row["attempts"]>0,"attempts")
        last = -1
        for e in row["events"]:
            require(type(e["call"]) is int and last<e["call"]<row["attempts"]
                    and e["kind"] in ("transient","lost_response","dedup","lost_response_dedup","stale_read")
                    and e["tool"],"fault log")
            last = e["call"]
    require(set(index)==grid,"missing episode")
    rows = list(index.values())
    counts = {"episodes":len(rows),"exposed":sum(bool(r["events"]) for r in rows)}
    for f in ("db","total"):
        counts[f+"_agreement"] = sum(len({r[m][f] for m in "ABC"})==1 for r in rows)
        for m in "ABCD":
            counts[m+"_"+f] = int(sum(r[m][f] for r in rows))
        for transition in ("00","01","10","11"):
            counts[f+"_"+transition] = sum("".join(str(int(r[m][f])) for m in "BD")==transition for r in rows)
    for m in "BC":
        for field in ("strict_error","divergence","hash_difference"):
            counts[m+"_"+field] = sum(r[m][field] for r in rows)
    counts["fallback_match"] = sum(r["C"]["fallback"] and r["C"]["replay"]==r["live"] for r in rows)
    counts["strict_ungraded"] = sum("error" in r["S"] for r in rows)
    equal(counts,read(folder/"summary.json"),"summary")
    equal(counts,spec[mode],"reviewed targets")
    mismatches = [["domain","task","condition","process","seed","live_db","D_db","live_total","D_total"]]
    for key,r in index.items():
        if r["D"]["replay"]!=r["live"] or r["B"]["total"]!=r["D"]["total"]:
            mismatches.append(list(map(str,key))+[str(int(r[m][k])) for k in ("db","total") for m in "BD"])
    equal(list(csv.reader((folder/"mismatches.csv").read_text().splitlines())),mismatches,"mismatch rows")
    digest = sha(canonical([index[k] for k in sorted(index)]).encode())
    require(digest==spec["records"][mode],"reviewed identities and outcomes")
    return index


def environment(folder,mode):
    metadata = read(folder/"environment.json")
    rev = ("033bf082f48e4a3c6a1256208e93cf2ce9c3bb6f" if mode=="replay"
           else "768f3d8fe8528b4f32a5096f9ed008ae50f48ead")
    require(metadata["benchmark"]==rev and metadata["plugin"]=="ce715c35cfaaf1efb8f05056f498129e3cced0c6"
            and metadata["python"]=="3.12.13","revisions")
    packages = {k.lower().replace("_","-"):v for k,v in metadata["packages"].items()}
    require(packages["tau2"]=="2.0.0" and packages["tau2-faults"]=="0.1.0","packages")
    equal(metadata["imports"],["env/lib/python3.12/site-packages/tau2_faults/__init__.py",
                               "bench/src/tau2/__init__.py"],"imports")


def audit(root, fresh=None):
    path = root/"data/reference.json"
    require(sha(path.read_bytes())==SPEC_SHA,"reviewed specification")
    spec = read(path)
    equal(read(root/"data/tasks.json"),spec["tasks"],"task order")
    if fresh:
        mode,folder = fresh
        require(folder.resolve()!= (root/"results"/mode).resolve(),"use an independent run directory")
        environment(folder,mode)
        if mode=="replay":
            replay(folder,spec)
        else:
            diagnostic(folder,mode,spec)
        return
    for mode in ("replay","smoke","full"):
        environment(root/"results"/mode,mode)
    paper(root,spec)
    replay(root/"results/replay",spec)
    full = diagnostic(root/"results/full","full",spec)
    smoke = diagnostic(root/"results/smoke","smoke",spec)
    for k,v in smoke.items():
        equal(v,full[k],"smoke/full overlap")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group()
    group.add_argument("--fresh",nargs=2,metavar=("MODE","DIRECTORY"))
    group.add_argument("--semantic",action="store_true")
    group.add_argument("--manifest",action="store_true")
    args = p.parse_args()
    if args.fresh:
        mode,directory = args.fresh
        require(mode in ("replay","smoke","full"),"mode")
        audit(ROOT,(mode,Path(directory)))
        print("PASS fresh",mode)
    else:
        if not args.semantic:
            integrity(ROOT)
            print("PASS manifest")
        if not args.manifest:
            audit(ROOT)
            print("PASS archived Table 4, replay, smoke and full")
