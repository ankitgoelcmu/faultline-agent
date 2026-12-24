# Paper 1 replay and archived outcome checks · 1.0.0

[Ankit Goel, *Tool Contracts and Output Defenses Under Agent Faults*, preprint v1](https://doi.org/10.20944/preprints202611.2064.v1) · [Software citation](CITATION.cff) · Software DOI 10.5281/zenodo.25615381

## Offline · Python 3.12 standard library

From this directory, run the following. Absolute paths to the scripts work from any directory.

```sh
python3.12 audit.py
python3.12 -O tests.py
python3.12 table4.py
```

Expect PASS for the manifest, archived records and controls. Use `--manifest` or `--semantic` on audit.py to isolate the two checks. The CSV recount uses 1,200 saved grades from the [public trace archive](PROTOCOL.md). No new model observations were collected.

| Support store at 20% bursty faults | Retry | Safe retry | Gains / losses | Difference | Missing |
|---|---:|---:|---:|---:|---:|
| Sonnet 5.5 | 118/150 | 146/150 | 28 / 0 | +18.7 pp | 0 |
| Haiku 5.5 | 117/150 | 146/150 | 29 / 0 | +19.3 pp | 0 |
| Gemma 4 | 117/150 | 143/150 | 28 / 2 | +17.3 pp | 0 |
| Qwen3-Coder-Next | 81/150 | 95/150 | 14 / 0 | +9.3 pp | 0 |

## Scripted · Git, Bash, uv 0.11.16 and public downloads

These commands install pinned Python 3.12.13 environments. No keys or models are needed. Run from the package root. Each mode creates a fresh directory, refuses reuse and audits its own outputs.

```sh
RC="$PWD"
cd "$(mktemp -d)"
bash "$RC/run.sh" replay
bash "$RC/run.sh" smoke
bash "$RC/run.sh" full
python3.12 "$RC/audit.py" --fresh full "$PWD/full"
```

Replay expects 60/60 matching states, 28/30 baseline and 30/30 idempotent successes. Smoke checks eight episodes. The full [post hoc diagnostic](PLAN.md) concerns a [reconstruction of issue 608](SOURCES.md). Of 600 episodes, 422 saw faults. A/B/C agreed on all DB and total rewards. Ordinary strict replay alone left 134 ungraded. C's fallback matched live in 129 of those cases. Plug-in replay always matched.

Across the same histories, D (ordinary lenient replay alone) and C's fallback reached identical states where fallback ran. [Five final states](results/full/mismatches.csv) differed from live. Live grading passed 584 and D passed 580 for both DB and total. Four passes became failures, none changed the other way, 580 passed both and 16 failed both. These changes concern D alone. They do not establish what occurred in November or alter the separate model study.

[Provenance and limitations](SOURCES.md) · [Voluntary discrepancy report](REPORT.md) · [Fresh research protocol](PROTOCOL.md)
