"""Force specific fault draws on a single pending retail order."""
import json
from pathlib import Path
EXPECTED = {
    "never_committed": (["transient"], "pending", 0),
    "reply_lost": (["lost_response"], "cancelled", 1),
    "retry_suppressed": (["lost_response", "dedup"], "cancelled", 1),
}


def run(name):
    make = registry.get_env_constructor("retail")
    live, replay = make(), make()
    oid = next(k for k, v in live.tools.db.orders.items() if v.status == "pending")
    retry = name == "retry_suppressed"
    tf.CONFIG = tf.FaultConfig("idempotent" if retry else "baseline", 1.0,
                               lost_share=float(name != "never_committed"))
    ep = tf.make_schedule(tf.CONFIG, name, 1)
    ep.faulted[1] = False
    live._fault_episode = ep
    history, steps = [], []
    initial = live.get_db_hash()
    for i in range(2 if retry else 1):
        call = ToolCall(id=str(i), name="cancel_pending_order", requestor="assistant",
                        arguments=dict(order_id=oid, reason="no longer needed"))
        before = live.get_db_hash()
        reply = live.get_response(call)
        history.extend([AssistantMessage(role="assistant", tool_calls=[call]), reply])
        steps.append(dict(call=i, before=before, after=live.get_db_hash(), error=reply.error, changed=before != live.get_db_hash(),
                          status=live.tools.db.orders[oid].status))
    replay.set_state(None, None, history)

    def state(env):
        return dict(status=env.tools.db.orders[oid].status, hash=env.get_db_hash())

    actual, rebuilt = state(live), state(replay)
    return dict(initial=initial, actual=actual, replayed=rebuilt, events=ep.log,
                attempts=ep.calls, steps=steps, distinct_effects=sum(s["changed"] for s in steps),
                differences=[k for k in actual if actual[k] != rebuilt[k]])


def validate(rows, expected=EXPECTED):
    if set(rows) != set(EXPECTED):
        raise ValueError("case coverage")
    for name, row in rows.items():
        events, status, effects = expected[name]
        if [e["kind"] for e in row["events"]] != events or row["attempts"] != len(events):
            raise ValueError("fault coverage "+name)
        if row["actual"] != row["replayed"] or row["differences"]:
            raise ValueError("replay mismatch "+name)
        if (row["actual"]["status"] != status or row["distinct_effects"] != effects
                or (row["initial"] != row["actual"]["hash"]) != bool(effects)
                or [s["error"] for s in row["steps"]] != [e != "dedup" for e in events]
                or [s["changed"] for s in row["steps"]] != [e == "lost_response" for e in events]):
            raise ValueError("unexpected state "+name)


def negative_checks(rows):
    import copy
    wrong = dict(EXPECTED, reply_lost=(["lost_response"], "pending", 1))
    missing, silent, divergent = [copy.deepcopy(rows) for _ in range(3)]
    missing.pop("reply_lost")
    silent["never_committed"]["events"].clear()
    divergent["reply_lost"]["replayed"]["hash"] = "wrong"
    outcomes = []
    for data, expectation, error in [(rows, wrong, "unexpected state"), (missing, EXPECTED, "case"),
                                     (silent, EXPECTED, "fault"), (divergent, EXPECTED, "replay")]:
        try:
            validate(data, expectation)
        except ValueError as e:
            if not str(e).startswith(error):
                raise
            outcomes.append(dict(expected=error, exception=type(e).__name__, message=str(e)))
        else:
            raise AssertionError("undetected "+error)
    return outcomes


if __name__ == "__main__":
    from loguru import logger
    logger.remove()
    from tau2.data_model.message import AssistantMessage, ToolCall
    from tau2.registry import registry
    import tau2_faults as tf

    tf.install()
    rows = {name:run(name) for name in EXPECTED}
    Path("cases.json").write_text(json.dumps(rows, indent=2)+"\n")
    validate(rows)
