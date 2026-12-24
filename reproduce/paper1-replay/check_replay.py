import json
import re
from pathlib import Path
from cases import validate, negative_checks

rows = json.loads(Path("cases.json").read_text())
validate(rows)
outcomes = negative_checks(rows)
tests = Path("tests.txt").read_text().splitlines()
assert set(tests) == {"ok test_"+key for key in [
    "replay_matches_live_under_every_fault", "no_faults_gives_full_reward_on_reference_actions",
    "lost_response_duplicates_only_without_idempotency", "same_dice_for_both_conditions"]}
quick = {}
for line in Path("quickstart.txt").read_text().splitlines():
    if line.startswith(("baseline ", "idempotent ")):
        solved, n, lost, dedup, matched, total = map(int, re.findall(r"\d+", line))
        condition = line.split()[0]
        assert n == total == matched == 30 and lost > 0
        assert (dedup > 0) == (condition == "idempotent")
        quick[condition] = dict(solved=solved, tasks=n, lost=lost, dedup=dedup, matched=matched)
assert set(quick) == {"baseline", "idempotent"}
Path("replay.json").write_text(json.dumps(dict(quickstart=quick, tests=tests,
    rejected=outcomes), indent=2)+"\n")
print("Replay checks passed")
