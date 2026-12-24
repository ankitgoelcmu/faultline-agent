# Paper 1 · Archived outcomes and fresh observations

Primary source — Ankit Goel, [Tool Contracts and Output Defenses Under Agent Faults, v1](https://doi.org/10.20944/preprints202611.2064.v1), Table 4. See also [preregistration](https://osf.io/fe67v/). Table 4 gives rounded percentages. Table 5 reports paired differences. Subtract unrounded rates.

## Audit the inputs

The [public v1 release](https://github.com/ankitgoelcmu/faultline-agent/releases/tag/v1.0) asset faultline-traces-v1.tar.gz has SHA-256
`24449105119a32ef243229179fd0f5182ebc3883c79bd65cd35a9e746715dd8d`.
Only factual outcomes are included here. They come from results/main-realistic-{sonnet,haiku,gemma4-26b,qwen3-coder-next-latest}/episodes.csv and the corresponding run.json settings. No transcripts, customer data or benchmark inputs are bundled. To independently regenerate the projection from a downloaded asset, use Python 3.12 from this directory with a fresh output filename.

```sh
python3.12 table4.py --archive faultline-traces-v1.tar.gz --csv regenerated.csv
cmp data/outcomes.csv regenerated.csv
```

The CSV columns are model, task, trial, condition and binary passed. All rows are support-store observations at 0.20 bursty faults. Join retry and safe_retry by model, task and trial. The script reports observed denominators, missing IDs and safe minus retry in percentage points. It rejects duplicates and invalid cells and suppresses the contrast on incomplete pairs. It reuses saved grades without rerunning the agents or independently adjudicating transcripts.

## Outside research protocol · no inference in this release

1. Before running, record a hypothesis, exact model and weights digest, inference server version, sampling settings, prompts, task manifest, seed rule, retry budget, exclusions and stopping rule. A new model is an **extension**. For fresh seeds with the same model, use a separate checkout and predeclare a salt in lab/run.py, changing the seed call to `seed_for("new-panel-01", task["id"], rate, trial)` in both arms. Save the diff. Model sampling seeds and fault schedules are distinct.
2. Use [faultline-agent](https://github.com/ankitgoelcmu/faultline-agent) v1.0.1 at 3689b02b98acf02ac610f4e8359edbae781af485 in its own environment. Install its requirements and choose an available tool-capable local Ollama model. In a new output directory, an outside researcher can run

   ```sh
   python -m lab.run --agent ollama --model "$MODEL" --preset realistic --tasks all \
     --conditions retry,safe_retry --fault-rates 0.20 --trials 5 --workers 1 \
     --fault-model bursty --burst-len 4 --lost-share 0.5 --stale-rate 0.1 --out results/new-panel-01
   ```

3. Freeze run.json, episodes.csv, code revision, environment and failure logs. Verify 30 tasks × 5 trials × 2 arms, using identical fault seeds across each pair. Report missing pairs and infrastructure failures without selectively replacing failures. For each complete panel compute 100 × sum(safe passed − retry passed) / 150. Report each numerator, denominator, discrepancy and uncertainty with tasks as clusters. Keep fresh observations separate from the provided CSV.

The separate τ²-bench experiment compared baseline with idempotency on 26 airline and 30 retail tasks under uniform faults, without stale reads. The Claude models never repeated a write there and the open models rarely did. That leaves few occasions to suppress a duplicate. No detectable gain does not establish equivalence. Neither scripted path measures that model effect.

## Release verification

For v1.0.0 the public GitHub v1 asset was downloaded without authentication and its digest was verified. Regeneration produced the exact bytes of data/outcomes.csv. The offline audit independently counts the supplied CSV. It does not download or regenerate the original archive. Gains and losses count paired 0→1 and 1→0 transitions. Whole percentages are rounded after division, and differences are computed before rounding.
