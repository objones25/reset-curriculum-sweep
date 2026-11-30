import pytest
from fixtures.payloads import (
    LADDER,
    final_round_payload,
    first_sweep_payload,
    history_with_bad_step,
    int_valued_kw_payload,
    inverted_payload,
    inverted_random_payload,
    no_auc_payload,
    none_kw_payload,
    retry_payload,
    rung0_payload,
    rung0_payload_with_history,
    running_payload,
    sweep_summary_payload,
    tampered_lr_payload,
    tuning_payload,
)

from resetsweep.results.records import (
    SUMMARY_KEYS_V2,
    SummarySchemaError,
    UnknownRunKind,
    infer_ladder,
    labels,
    parse_curve,
    parse_run,
    read_summary,
    run_kind,
    summary_values,
)
from resetsweep.sweep.arms import Arm


def test_infer_ladder_from_this_sweeps_budgets():
    assert infer_ladder([8071729, 24215187, 72645561, 8071729]) == (
        8071729,
        24215187,
        72645561,
    )


def test_infer_ladder_rejects_budgets_not_three_apart():
    with pytest.raises(ValueError):
        infer_ladder([8071729, 24215188])


def test_tuning_run_is_detected_by_eval_schedule():
    assert (
        run_kind({"eval_every_steps": 983040, "step_budget": 983040}, None) == "tuning"
    )


def test_sweep_run_needs_twenty_evals():
    assert (
        run_kind({"eval_every_steps": 403586, "step_budget": 8071720}, None) == "sweep"
    )
    with pytest.raises(UnknownRunKind):
        run_kind({"eval_every_steps": 7, "step_budget": 100}, None)


def test_real_sweep_budgets_are_sweep_runs():
    # The real budgets are not multiples of 20; eval_every is the budget floor-divided by 20.
    assert (
        run_kind({"eval_every_steps": 403586, "step_budget": 8071729}, None) == "sweep"
    )
    assert (
        run_kind({"eval_every_steps": 3632278, "step_budget": 72645561}, None)
        == "sweep"
    )


def test_sweep_summary_run_by_job_type():
    assert run_kind({"sweep_id": "x"}, "sweep") == "sweep_summary"


def test_round_from_budget():
    assert parse_run(final_round_payload(), ladder=LADDER).round == 2


def test_tuning_and_summary_runs_have_no_round():
    assert parse_run(tuning_payload(), ladder=LADDER).round is None
    s = parse_run(sweep_summary_payload(), ladder=LADDER)
    assert (s.kind, s.round, s.arm_id_verified, s.task) == (
        "sweep_summary",
        None,
        None,
        None,
    )


def test_retry_seed_splits_into_base_and_attempt():
    r = parse_run(retry_payload(seed=1001), ladder=LADDER)
    assert (r.base_seed, r.attempt) == (1, 1)


def test_infer_ladder_rejects_three_budgets_with_wrong_ratio():
    with pytest.raises(ValueError):
        infer_ladder([8071729, 24215187, 72645562])


def test_missing_auc_is_not_ok_inferred():
    r = parse_run(no_auc_payload(), ladder=LADDER)
    assert (r.status, r.status_source, r.auc) == ("not_ok", "inferred", None)


def test_running_run_is_running_not_not_ok():
    r = parse_run(running_payload(), ladder=LADDER)
    assert (r.status, r.status_source) == ("running", "inferred")


def test_finished_run_with_auc_is_ok_inferred():
    r = parse_run(rung0_payload(), ladder=LADDER)
    assert (r.status, r.status_source, r.auc) == ("ok", "inferred", 0.25)


def test_arm_id_is_recomputed_from_config():
    assert parse_run(rung0_payload(), ladder=LADDER).arm_id_verified is True
    assert parse_run(tampered_lr_payload(), ladder=LADDER).arm_id_verified is False


def test_arm_id_survives_wandb_turning_integral_floats_into_ints():
    p = int_valued_kw_payload()
    assert p["config"]["method_kw"] == {"p_task": 1}
    assert p["config"]["ppo"]["vf_coef"] == 1
    r = parse_run(p, ladder=LADDER)
    assert r.arm_id_verified is True
    assert r.method_kw == '{"p_task":1.0}'
    assert r.task_kw == '{"lanes":5,"trap_scale":2.0}'


def test_labels_restore_float_types_and_equal_the_real_arm_label():
    r = parse_run(int_valued_kw_payload(), ladder=LADDER)
    arm = Arm(
        task="maze_trap",
        task_kw=(("lanes", 5), ("trap_scale", 2.0)),
        method="buffer_scored",
        method_kw=(("p_task", 1.0),),
        score="slope",
        score_kw=(("form", "abs"),),
    )
    assert r.arm_label == arm.label()
    assert r.arm_label == (
        "maze_trap[lanes=5,trap_scale=2.0]/buffer_scored[p_task=1.0]/slope[form=abs]"
    )
    assert r.group_label == "maze_trap[lanes=5,trap_scale=2.0]"
    assert r.config_label == arm.label().split("/", 1)[1]


def test_unverified_run_keeps_the_coerced_wandb_values():
    p = tampered_lr_payload()
    p["config"]["method_kw"] = {"p_task": 1}
    r = parse_run(p, ladder=LADDER)
    assert (r.arm_id_verified, r.method_kw) == (False, '{"p_task":1}')


def test_arm_id_still_fails_when_an_int_valued_setting_changes():
    p = int_valued_kw_payload()
    p["config"]["method_kw"] = {"p_task": 0}
    assert parse_run(p, ladder=LADDER).arm_id_verified is False


def test_none_kw_hashes_like_empty_kw():
    r = parse_run(none_kw_payload(), ladder=LADDER)
    assert r.arm_id_verified is True
    assert (r.task_kw, r.score_kw, r.score) == ("{}", "{}", None)


def test_nan_summary_strings_become_none_and_numbers_are_mapped():
    r = parse_run(first_sweep_payload(), ladder=LADDER)
    assert r.ever_succeeded_share is None
    assert (r.final_success, r.steps_to_first_reward, r.wall_s, r.steps_per_s) == (
        0.5,
        4096,
        16.0,
        5.0e5,
    )
    assert (r.env_steps_total, r.env_steps_train, r.env_steps_walk) == (
        8071720,
        8071720,
        0,
    )


def test_unknown_budget_in_ladder_is_an_error():
    with pytest.raises(ValueError):
        parse_run(rung0_payload(), ladder=(1, 3, 9))


def test_labels_sort_settings_and_drop_task_for_config_label():
    g, c, a = labels(
        {
            "task": "maze_trap",
            "task_kw": {"trap_scale": 2.0},
            "method": "buffer_scored",
            "method_kw": {"p_task": 0.5},
            "score": "slope",
            "score_kw": {"form": "abs"},
        }
    )
    assert (g, c, a) == (
        "maze_trap[trap_scale=2.0]",
        "buffer_scored[p_task=0.5]/slope[form=abs]",
        "maze_trap[trap_scale=2.0]/buffer_scored[p_task=0.5]/slope[form=abs]",
    )


def test_labels_nest_inner_kw_and_handle_no_score():
    r = parse_run(inverted_payload(), ladder=LADDER)
    assert r.config_label == (
        "buffer_scored[p_task=0.5]/inverted[inner=critic_loss,inner_kw={form=pos_value_loss}]"
    )
    assert r.score_kw == '{"inner":"critic_loss","inner_kw":{"form":"pos_value_loss"}}'
    assert r.arm_id_verified is True
    u = parse_run(rung0_payload(), ladder=LADDER)
    assert (u.group_label, u.config_label, u.arm_label) == (
        "maze",
        "uniform/-",
        "maze/uniform/-",
    )


def test_inverted_without_inner_kw_gets_its_empty_inner_kw_back():
    p = inverted_random_payload()
    assert "inner_kw" not in p["config"]["score_kw"]
    r = parse_run(p, ladder=LADDER)
    assert r.arm_id_verified is True
    assert r.score_kw == '{"inner":"random","inner_kw":{}}'
    assert (
        r.config_label == "buffer_scored[p_task=0.5]/inverted[inner=random,inner_kw={}]"
    )


def test_curve_uses_step_and_recomputes_auc():
    p = rung0_payload_with_history()
    pts = parse_curve(p)
    assert len(pts) == 21 and pts[0].env_steps == 0
    assert (pts[1].env_steps, pts[1].success, pts[1].ret, pts[1].reached) == (
        403586,
        0.05,
        0.5,
        1.0,
    )
    assert parse_run(p, ladder=LADDER).auc_verified is True


def test_auc_verified_is_false_when_summary_auc_differs():
    p = rung0_payload_with_history()
    p["summary"]["auc"] = 0.123
    assert parse_run(p, ladder=LADDER).auc_verified is False


def test_auc_verified_is_none_without_history_or_auc():
    assert parse_run(rung0_payload(), ladder=LADDER).auc_verified is None
    p = rung0_payload_with_history()
    # No end-of-run summary, as a failed run leaves it: a v2 summary without its auc alone
    # is refused (test_a_current_summary_missing_a_key_is_refused).
    p["summary"] = {k: v for k, v in p["summary"].items() if k not in SUMMARY_KEYS_V2}
    assert parse_run(p, ladder=LADDER).auc_verified is None


def test_curve_rejects_step_disagreeing_with_env_steps_total():
    with pytest.raises(ValueError):
        parse_curve(history_with_bad_step())


# --- summary schemas: the first sweep's keys (v1) and train.py's current keys (v2) --------------


def test_a_new_sweep_run_is_read_with_the_current_keys():
    p = rung0_payload()
    r = parse_run(p, ladder=LADDER)
    v = summary_values(r)
    assert v.schema == "v2"
    assert (v.reached_success, v.steps_to_first_success) == (1.0, 4096)
    assert (v.success_at_start, v.best_success, v.pool_success_share) == (
        0.0,
        0.75,
        None,
    )
    assert (v.train_wall_s, v.eval_wall_s) == (12.0, 3.0)
    assert (v.optimizer_steps, v.optimizer_steps_planned) == (96, 120)
    assert v.train_fingerprint == p["summary"]["train_fingerprint"]
    # The first sweep's keys are absent, not read from somewhere else.
    assert (v.reached_reward, v.steps_to_first_reward, v.ever_succeeded_share) == (
        None,
        None,
        None,
    )
    assert (r.reached_reward, r.steps_to_first_reward, r.ever_succeeded_share) == (
        None,
        None,
        None,
    )


def test_a_first_sweep_run_is_read_with_the_old_keys_and_says_so():
    r = parse_run(first_sweep_payload(), ladder=LADDER)
    v = summary_values(r)
    assert v.schema == "v1"
    assert (v.reached_reward, v.steps_to_first_reward) == (1.0, 4096)
    assert (r.reached_reward, r.steps_to_first_reward) == (1.0, 4096)
    assert (v.reached_success, v.steps_to_first_success, v.train_wall_s) == (
        None,
        None,
        None,
    )


def test_a_run_without_an_end_of_run_summary_has_schema_none():
    assert summary_values(parse_run(no_auc_payload(), ladder=LADDER)).schema == "none"
    assert summary_values(parse_run(running_payload(), ladder=LADDER)).schema == "none"


def test_a_summary_with_both_schemas_keys_is_refused():
    p = rung0_payload()
    p["summary"]["reached_reward"] = 1.0
    with pytest.raises(SummarySchemaError, match="both"):
        parse_run(p, ladder=LADDER)


def test_a_finished_summary_with_neither_schemas_keys_is_refused():
    p = rung0_payload()
    del p["summary"]["reached_success"]
    with pytest.raises(SummarySchemaError, match="neither"):
        parse_run(p, ladder=LADDER)


@pytest.mark.parametrize("key", ["train_wall_s", "optimizer_steps", "best_success"])
def test_a_current_summary_missing_a_key_is_refused(key: str):
    p = rung0_payload()
    del p["summary"][key]
    with pytest.raises(SummarySchemaError, match=key):
        parse_run(p, ladder=LADDER)


def test_a_current_summary_may_leave_out_the_keys_train_writes_as_nan():
    # W&B leaves NaN values out of the exported summary (the first sweep's ok runs that never
    # reached the reward have no `steps_to_first_reward`), so these two may be missing.
    summary = dict(rung0_payload()["summary"])
    del summary["steps_to_first_success"], summary["pool_success_share"]
    v = read_summary(summary)
    assert (v.schema, v.steps_to_first_success, v.pool_success_share) == (
        "v2",
        None,
        None,
    )


def test_the_current_key_set_is_what_the_fixture_writes():
    summary = rung0_payload()["summary"]
    assert SUMMARY_KEYS_V2 <= summary.keys()
