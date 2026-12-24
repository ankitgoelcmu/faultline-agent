"""Scripted reconstruction of issue 608. Run through run.sh."""
import csv
from copy import deepcopy
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from loguru import logger
logger.remove()
from tau2.environment.environment import Environment
from tau2.evaluator import evaluator_env as evaluator
from tau2.registry import registry

original_response = Environment.get_response
ordinary = Environment.set_state
sys.path.insert(0, str(Path("plugin/tests").resolve()))
import test_replay as test
import tau2_faults as tf

wrapped_response = Environment.get_response
wrapped = Environment.set_state
assert wrapped != ordinary
tasks = json.loads(Path(__file__).with_name("data").joinpath("tasks.json").read_text())
conditions = ("baseline", "idempotent")
processes = ("uniform", "bursty")
seeds = (1, 2, 3)


def hashes(env):
    return [env.get_db_hash(), env.get_user_db_hash()]


def grade(mode, ctor, task, history, live):
    """Run one evaluator pass. S is strict replay without live hashes."""
    ordinary_mode = mode in 'CDS'
    use_live = mode in 'BC'
    strict = mode != 'D'
    call_path, captures = [], []
    check = evaluator.check_db
    replay = evaluator.replay_predicted_environment

    def trace(**kw):
        assert kw['strict_replay'] is strict and kw['live_state_recorded'] is use_live
        call_path.append([kw['strict_replay'], kw['live_state_recorded']])
        assert tf._EPISODE.get() is None
        if ordinary_mode:
            assert Environment.set_state is ordinary and Environment.get_response is original_response
        return replay(**kw)

    def capture(**kw):
        supplied = [kw['live_db_hash'], kw['live_user_db_hash']]
        assert supplied == (live if use_live else [None, None])
        gold, pred = kw['gold_environment'], kw['predicted_environment']
        assert gold is not pred
        captures.append((hashes(gold), hashes(pred), kw['replay_error'] is not None))
        return check(**kw)

    options = dict(live_db_hash=live[0], live_user_db_hash=live[1]) if use_live else {}
    with patch.object(Environment, 'set_state', ordinary if ordinary_mode else wrapped), \
         patch.object(Environment, 'get_response', original_response if ordinary_mode else wrapped_response), \
         patch.object(evaluator, 'replay_predicted_environment', trace), \
         patch.object(evaluator, 'check_db', capture):
        try:
            reward = evaluator.EnvironmentEvaluator.calculate_reward(
                ctor, deepcopy(task), deepcopy(history), strict_replay=strict, **options)
        except ValueError as e:
            if mode != 'S' or not str(e).startswith('Tool call:'):
                raise
            assert not captures and call_path == [[True,False]]
            return dict(error="ValueError: tool response mismatch")
    assert len(captures) == 1 and call_path == [[strict,use_live]]
    gold, state, failed = captures[0]
    info = reward.info or {}
    assert failed == bool(info.get('replay_error'))
    assert not failed or mode == 'C'
    assert reward.db_check.db_reward == float((live if use_live else state) == gold)
    return dict(db=reward.db_check.db_reward, total=reward.reward, replay=state,
                gold=gold, strict_error=failed, fallback=failed, hash_difference=state != live,
                divergence=info['replay_divergence'] if use_live else None,
                strict=strict, live_supplied=use_live, ordinary=ordinary_mode)


def run_task(job):
    domain, task, draws = job
    ctor = registry.get_env_constructor(domain)
    rows = []
    for condition, process, seed in itertools.product(conditions, processes, draws):
        cfg = tf.FaultConfig(condition, 0.4, process, 4.0, 0.5, 0.3)
        env, traj, ep = test.scripted_episode(domain, task, cfg, seed)
        live = hashes(env)
        row = dict(identity=[domain, task.id, condition, process, seed],
                   events=ep.log, attempts=ep.calls, live=live)
        before = deepcopy((task,traj))
        for mode in 'ABCDS':
            row[mode] = grade(mode, ctor, task, traj, live)
            assert (task,traj) == before and hashes(env) == live
        assert row['C']['replay'] == row['D']['replay']
        assert all(row[m]['gold'] == row['A']['gold'] for m in 'BCD')
        assert ('error' in row['S']) == row['C']['strict_error']
        rows.append(row)
    return rows


def summarize(rows, expected, full):
    assert {tuple(r['identity']) for r in rows} == expected and len(rows) == len(expected)
    counts = dict(episodes=len(rows), exposed=sum(bool(r['events']) for r in rows))
    for field in ('db','total'):
        counts[field+'_agreement'] = sum(r['A'][field]==r['B'][field]==r['C'][field] for r in rows)
        for m in 'ABCD':
            counts[m+'_'+field] = sum(int(r[m][field]) for r in rows)
        for x,y in itertools.product(range(2),repeat=2):
            counts[f'{field}_{x}{y}'] = sum(r['B'][field]==x and r['D'][field]==y for r in rows)
    for m in 'BC':
        for k in ('strict_error','divergence','hash_difference'):
            counts[m+'_'+k] = sum(r[m][k] for r in rows)
    counts['fallback_match'] = sum(r['C']['fallback'] and not r['C']['hash_difference'] for r in rows)
    counts['strict_ungraded'] = sum('error' in r['S'] for r in rows)
    with open('mismatches.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['domain','task','condition','process','seed','live_db','D_db','live_total','D_total'])
        for r in rows:
            if r['D']['hash_difference'] or r['D']['total'] != r['B']['total']:
                out.writerow(r['identity']+[int(r[m][k]) for k in ('db','total') for m in 'BD'])
    Path('summary.json').write_text(json.dumps(counts,indent=2)+'\n')
    print(counts)


if __name__ == "__main__":
    full = sys.argv[1] == "full"
    draws = seeds if full else seeds[:1]
    jobs, expected = [], set()
    for domain in ("airline", "retail"):
        selected = test._tasks(domain, 25)
        assert [t.id for t in selected] == tasks[domain]
        for task in selected[:25 if full else 1]:
            jobs.append((domain, task, draws))
            expected.update(itertools.product([domain], [task.id], conditions, processes, draws))
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool, open("episodes.jsonl", "w") as out:
        for batch in pool.map(run_task, jobs):
            for row in batch:
                print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
                rows.append(row)
    summarize(rows, expected, full)
