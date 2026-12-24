# Revision and comparison record

## Scripted replay

[Published wheel](https://pypi.org/project/tau2-faults/0.1.0/) tau2_faults-0.1.0-py3-none-any.whl SHA-256
`72126f96f671e078e4bed53e90441c7d269d17ab6d36cbe8bf08eb1d989f89ee`.
[Repository v0.1.0](https://github.com/ankitgoelcmu/tau2-faults/tree/ce715c35cfaaf1efb8f05056f498129e3cced0c6) supplies plugin/examples/quickstart.py and plugin/tests/test_replay.py. Neither ships in the wheel.
The [documented benchmark](https://github.com/ankitgoelcmu/tau2-faults#install) is 033bf082f48e4a3c6a1256208e93cf2ce9c3bb6f. The script fetches sparse benchmark checkouts under each mode's bench/ and uses bench/data. It checks the imported module's installed path and compares its bytes to the tagged source. See results/*/environment.json for relative imports, revisions and every installed package. The lock includes build requirements. All package installs use wheels except the editable pinned benchmark.

cases.py forces three draws on the first pending retail order. A distinct effect here means an attempt changing the database hash, checked against the pending → cancelled transition. The refused call leaves it pending. The lost reply changes it once. The retry has two attempts and one change. check_replay.py invokes the checks in cases.py to reject an intentionally incorrect pending expectation after a lost reply, a missing case, a missing event and a changed replay hash. The separate repository tests include their own 600-episode grid.

## November reconstruction

[Issue 608](https://github.com/sierra-research/tau2-bench/issues/608) describes the ambiguity of a timeout after a cancellation. The [November 29 comparison](https://github.com/sierra-research/tau2-bench/issues/608#issuecomment-7248077195) specifies the design and aggregate targets. The surviving comparison example preserved in RC1 comes from the local tau2-faults repository, examples/compare_live_grading.py at 0bf8e9d2dde16e36be737492d7fb2cdb20523a56, committed December 1 (MIT, SHA-256 78fe96379e47a4aec7ff6b3e606894b7d255c85bd0ee118cfed78af58a36c152). Its public raw URL returned 404. Use run.sh for the instrumented reconstruction. It explicitly uses seeds 1, 2, 3, first 25 tasks with reference actions in each domain, two retries, both conditions, uniform and bursty schedules, rate 0.4, burst length 4, lost share 0.5 and stale rate 0.3. The release test uses the same grid. data/tasks.json freezes IDs derived from the November base, checked against loader order. Smoke uses the first task per domain and seed 1. The later scripts/compare_live_and_replay_grading.py at 25bd8ba625d4b78c4961e8aa9b1142188046499a in the local tau2-bench-pr609 checkout targets a different revision.

* **Upstream.** The [PR 609 force-push record](https://github.com/sierra-research/tau2-bench/compare/c7f66b2b1530ab22f58ec6b23ec111fefb977379..0c3d6838a5507d8db4d79aa14df7e1c9116dac90) identifies the pre-December 7 head. The [original diff](https://github.com/sierra-research/tau2-bench/commit/c7f66b2b1530ab22f58ec6b23ec111fefb977379.diff) applies against 4ce7c0397c1eb65c9bbe59aeacfe1ca44a1cd699. It records live hashes and grades against them while checking replay. The subsequent 0c3d6838a5507d8db4d79aa14df7e1c9116dac90 was excluded.
* **Local integration.** On 768f3d8fe8528b4f32a5096f9ed008ae50f48ead, git apply --3way reproduced two conflicting files. In src/tau2/evaluator/evaluator_env.py keep deepcopy and Optional, pass env_kwargs=deepcopy(env_kwargs) to both replay helpers and preserve the deep copies for gold. In its adjacent AGENTS.md retain both scoring notes as 8 and 8a. patches/tau2-bench.patch contains the combined result, applied alone. No adjustment to unrelated scoring APIs. The November comment reports three upstream test failures over missing communicate_scoring. This release invokes EnvironmentEvaluator directly and makes no claim that the upstream suite passes.
* **Evidence limits.** No original November merged tree, exact documentation resolution, contemporaneous environment lock, raw comparison log, independent task manifest or pre-commit script snapshot was recovered. The old head is inferred from public history. The tag's test and plug-in code also match the November 22 revision e372e8eee9e25b0b5898c1fff64a66df3834abab. Matching totals cannot establish identity with the historical trajectories.

## Post hoc diagnostic

The [plan](PLAN.md) identifies the inputs and source frozen before execution. Each episodes.jsonl row identifies domain, task, condition, fault process and seed. The driver generates each history once per run and deep-copies task and messages for every evaluator call. It checks the original objects and live DB hashes after each pass. Each constructor makes fresh environments. The two hashes are main and user, with null for the absent user database.

| Pass | Evaluator input | Source of DB grade |
|---|---|---|
| A | Strict plug-in replay | Replayed state |
| B | Live hashes and strict plug-in replay | Live state |
| C | Live hashes and ordinary strict replay with lenient fallback | Live state |
| D | Ordinary lenient replay from the start, no live hashes | Replayed state |
| S | Ordinary strict replay alone, no live hashes | Replayed state or an ungraded exception |

For C, D and S the driver restores both original Environment methods. The replay helper records whether the evaluator received live hashes and the actual strictness setting. The check_db observer sees the gold environment after the evaluator initializes it and performs reference actions. The driver compares the appropriate actual state with that gold on every graded pass. Total reward is separately observed from EnvironmentEvaluator. It equals DB reward on this grid. No communication judge runs.

C flags a strict response mismatch even when lenient replay of a fresh database ultimately matches live. D starts leniently and reaches the same final replay state as C on all rows. For S, a strict error returns only an error field. Running S on all rows supplies controls with the same task, process and condition wherever a clean seed exists. The ordinary replay can repeat a write suppressed by plug-in deduplication.

The independent audit checks the full Cartesian product, individual grades and summaries, including both directions of change. data/reference.json pins the reviewed expectations and canonical row digests separately from output summaries. Canonicalization sorts by identity and JSON keys. Machine metadata is excluded from scientific comparisons. SHA256SUMS checks file integrity separately. For a fresh run the selected directory is mandatory and no frozen output file is consulted.

## Rights and scope

Ankit Goel's code is MIT licensed. The only bundled benchmark patch targets the integration base above. It includes changes from Sierra Research's MIT project and PR 609, with the accompanying [notice](patches/Sierra-LICENSE). The benchmark and plug-in are fetched separately under their own terms. Included data are numerical outcomes, event classifications, tool names, identifiers and hashes. No benchmark databases, raw messages, model outputs or credentials are redistributed.
