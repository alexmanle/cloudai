# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, ClassVar

import pytest

from cloudai.configurator.trajectory import Trajectory
from cloudai.core import (
    BaseAgent,
    BaseAgentConfig,
    CloudAIGymEnv,
    JobIdRetrievalError,
    ProposalRejected,
    Registry,
    RewardOverrides,
    TestRun,
)
from cloudai.handlers import execute_experiment
from cloudai.models.output import Run
from tests.configurator.probe import (
    ProbeTestDefinition,
    ScriptedRunner,
    ScriptedSystem,
    SerialAgent,
    dse_runner,
    probe_test_run,
    scripted_system,
)


class PreparedDefinition(ProbeTestDefinition):
    prepared: ClassVar[list[TestRun]] = []
    cache_success_only: ClassVar[bool] = True
    preparation_fails: bool = False
    cleanup_fails: bool = False

    def validate_trial(
        self, tr: TestRun, action: dict[str, Any], env_params: dict[str, Any]
    ) -> tuple[dict[str, Any], TestRun]:
        if action.get("reject"):
            raise ProposalRejected("invalid revision")
        if action.get("unexpected"):
            raise ValueError("unexpected validation error")
        return copy.deepcopy(action), tr.apply_params_set({"x": action["x"]}, env_params=env_params)

    @contextmanager
    def prepare_trial(self, tr: TestRun) -> Iterator[TestRun]:
        workspace = tr.output_path / "workspace"
        try:
            workspace.mkdir()
            self.prepared.append(tr)
            if self.preparation_fails:
                raise RuntimeError("partial preparation failed")
            yield tr
        finally:
            if self.cleanup_fails:
                raise RuntimeError("cleanup failed")
            shutil.rmtree(workspace)


class ActionAgent(BaseAgent):
    def __init__(self, env: CloudAIGymEnv, config: BaseAgentConfig):
        super().__init__(env, config)
        self.max_steps = env.max_steps
        self.actions = iter(enumerate([{"x": 2, "revision": {"source": revision}} for revision in ("a", "b", "b")], 1))

    @staticmethod
    def get_config_class() -> type[BaseAgentConfig]:
        return BaseAgentConfig

    def configure(self, config: dict[str, Any]) -> None:
        return

    def select_action(self, observation=None):
        return next(self.actions, None)

    def update_policy(self, _feedback: dict[str, Any]) -> None:
        return


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CloudAIGymEnv:
    monkeypatch.setitem(Registry().agents_map, "probe_serial", SerialAgent)
    monkeypatch.setattr(PreparedDefinition, "prepared", [])
    system = scripted_system(tmp_path)
    tr = probe_test_run([1, 2, 3])
    tr.test = PreparedDefinition(**tr.test.model_dump())
    runner = dse_runner(system, ScriptedRunner, tr)
    return CloudAIGymEnv(tr, runner.runner, rewards=RewardOverrides())


@pytest.fixture
def system(env: CloudAIGymEnv) -> ScriptedSystem:
    assert isinstance(env.runner.system, ScriptedSystem)
    return env.runner.system


def test_default_trial_hooks_do_not_modify_the_input(base_tr: TestRun):
    base_tr.test.cmd_args.x = [1, 2]
    action, tr = base_tr.test.validate_trial(base_tr, {"x": 2}, {})
    with tr.test.prepare_trial(tr) as prepared:
        assert action == {"x": 2}
        assert prepared.test.cmd_args.x == 2
    assert base_tr.test.cmd_args.x == [1, 2]


def test_scalar_agent_preserves_actions_and_prepares_only_cache_misses(
    env: CloudAIGymEnv, system: ScriptedSystem, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setitem(Registry().agents_map, "actions", ActionAgent)
    tr = env.original_test_run
    tr.test.agent = "actions"
    tr.test.agent_steps = 3
    tr.test.cmd_args.x = 1
    assert tr.is_dse_job and tr.param_space == {}
    runner = dse_runner(system, ScriptedRunner, tr)
    monkeypatch.setattr(
        runner.runner,
        "get_run_output",
        lambda job, tr, result=None: Run(
            path=str(tr.output_path), jobid=str(job.id), step=tr.step, status="completed" if result else "pending"
        ),
    )

    assert execute_experiment(runner, [tr.test])

    records = Trajectory.load(runner.runner.scenario_root / tr.name / "0" / "trajectory.csv").records()
    actions = [{"x": 2, "revision": {"source": revision}} for revision in ("a", "b", "b")]
    assert [record["action"] for record in records] == actions
    assert [record["status"] for record in records] == ["completed", "completed", "cached"]
    assert len(PreparedDefinition.prepared) == 2
    assert all(not (tr.output_path / "workspace").exists() for tr in PreparedDefinition.prepared)
    best = runner.runner.experiment_output.snapshot().tests[0].dse
    assert best is not None and best.best_config == actions[0]


@pytest.mark.parametrize("success_only", [True, False])
def test_failed_result_cache_policy_is_explicit(
    env: CloudAIGymEnv, success_only: bool, monkeypatch: pytest.MonkeyPatch
):
    definition = env.original_test_run.test
    assert isinstance(definition, PreparedDefinition)
    monkeypatch.setattr(PreparedDefinition, "cache_success_only", success_only)
    definition.failing_with_metric_x = [1]
    trials = env.evaluate_batch([(1, {"x": 1}), (2, {"x": 1})])

    assert [trial.status for trial in trials] == ["failed", "failed" if success_only else "cached"]
    assert len(PreparedDefinition.prepared) == (2 if success_only else 1)
    assert all(not (tr.output_path / "workspace").exists() for tr in PreparedDefinition.prepared)
    assert trials[0].error_message


def test_inflight_followers_do_not_prepare(env: CloudAIGymEnv):
    env.max_parallelism = 2
    trials = env.evaluate_batch([(1, {"x": 1}), (2, {"x": 1})])

    assert [trial.status for trial in trials] == ["completed", "completed"]
    assert len(PreparedDefinition.prepared) == 1
    assert not (PreparedDefinition.prepared[0].output_path / "workspace").exists()


def test_expected_rejection_is_feedback_and_unexpected_error_propagates(env: CloudAIGymEnv, system: ScriptedSystem):
    trial = env.evaluate_batch([(1, {"reject": True})])[0]
    assert trial.status == "rejected"
    assert trial.error_message == "invalid revision"
    assert not PreparedDefinition.prepared
    assert not system.events

    with pytest.raises(ValueError, match="unexpected validation error"):
        env.evaluate_batch([(2, {"unexpected": True})])


def test_partial_preparation_failure_releases_resources(env: CloudAIGymEnv, system: ScriptedSystem):
    definition = env.original_test_run.test
    assert isinstance(definition, PreparedDefinition)
    definition.preparation_fails = True
    with pytest.raises(RuntimeError, match="partial preparation failed"):
        env.evaluate_batch([(1, {"x": 1})])

    assert not (PreparedDefinition.prepared[0].output_path / "workspace").exists()
    assert not system.events


def test_constraint_rejection_releases_prepared_resources(env: CloudAIGymEnv, system: ScriptedSystem):
    definition = env.original_test_run.test
    assert isinstance(definition, PreparedDefinition)
    definition.rejected_x = [1]
    assert env.evaluate_batch([(1, {"x": 1})])[0].status == "rejected"
    assert len(PreparedDefinition.prepared) == 1
    assert not (PreparedDefinition.prepared[0].output_path / "workspace").exists()
    assert not system.events


def test_resources_survive_until_completion_is_confirmed(env: CloudAIGymEnv, system: ScriptedSystem):
    checks = []

    def check_workspace():
        assert (PreparedDefinition.prepared[0].output_path / "workspace").is_dir()
        checks.append(True)

    system.on_pass(check_workspace)
    env.evaluate_batch([(1, {"x": 1})])
    assert checks
    assert not (PreparedDefinition.prepared[0].output_path / "workspace").exists()


def test_monitor_failure_retains_resources_until_cancelled_job_is_reaped(env: CloudAIGymEnv, system: ScriptedSystem):
    def fail():
        raise RuntimeError("monitor unavailable")

    system.on_pass(fail)
    with pytest.raises(RuntimeError, match="monitor unavailable"):
        env.evaluate_batch([(1, {"x": 1})])
    tr = PreparedDefinition.prepared[0]
    workspace = tr.output_path / "workspace"
    assert workspace.is_dir()

    system.on_pass(lambda: None)
    list(env.runner.poll_jobs())
    assert not workspace.exists()


def test_ambiguous_submission_retains_prepared_files(env: CloudAIGymEnv, monkeypatch: pytest.MonkeyPatch):
    def fail(_):
        raise JobIdRetrievalError("probe", "submit", "", "", "unknown job identity")

    monkeypatch.setattr(env.runner, "_submit_test", fail)
    with pytest.raises(JobIdRetrievalError):
        env.evaluate_batch([(1, {"x": 1})])
    tr = PreparedDefinition.prepared[0]
    workspace = tr.output_path / "workspace"
    assert workspace.is_dir()
    # This test has no real scheduler job; an operator can safely release it.
    env.runner.cleanup_trial(tr)
    assert not workspace.exists()


def test_submission_failure_releases_resources(env: CloudAIGymEnv):
    definition = env.original_test_run.test
    assert isinstance(definition, PreparedDefinition)
    definition.broken_x = [1]
    assert env.evaluate_batch([(1, {"x": 1})])[0].status == "failed"
    assert not (PreparedDefinition.prepared[0].output_path / "workspace").exists()


def test_cleanup_failure_is_visible(env: CloudAIGymEnv):
    definition = env.original_test_run.test
    assert isinstance(definition, PreparedDefinition)
    definition.cleanup_fails = True
    with pytest.raises(RuntimeError, match="cleanup failed"):
        env.evaluate_batch([(1, {"x": 1})])
    workspace = PreparedDefinition.prepared[0].output_path / "workspace"
    assert workspace.is_dir()
    shutil.rmtree(workspace)
