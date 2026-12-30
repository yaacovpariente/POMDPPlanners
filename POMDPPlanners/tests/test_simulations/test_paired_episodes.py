# SPDX-License-Identifier: MIT

"""Tests that planners compared in one batch face the same episodes.

Two episodes are paired when they share the initial state and, as long as the
actions agree, every later state, observation and reward. The policies here
follow the same scripted actions but use different amounts of random numbers,
which is what used to push two planners onto different environment noise.
"""

# pylint: disable=protected-access  # The task list is only reachable that way

import random
from typing import Any, List, Optional

import numpy as np
import pytest
import torch

from POMDPPlanners.core.belief import Belief, get_initial_belief
from POMDPPlanners.core.environment import Environment, SpaceType
from POMDPPlanners.core.policy import Policy, PolicyRunData, PolicySpaceInfo
from POMDPPlanners.core.simulation import EnvironmentRunParams, History
from POMDPPlanners.environments.cartpole_pomdp import CartPolePOMDP
from POMDPPlanners.environments.tiger_pomdp import TigerPOMDP
from POMDPPlanners.planners.mcts_planners.pomcpow import POMCPOW
from POMDPPlanners.simulations.episodes import run_episode
from POMDPPlanners.simulations.simulations_deployment.task_manager_configs import JoblibConfig
from POMDPPlanners.simulations.simulations_deployment.tasks import EpisodeSimulationTask
from POMDPPlanners.simulations.simulator import POMDPSimulator
from POMDPPlanners.tests.test_environments.test_env_api_conformance import (
    ENV_BUILDERS,
    _random_action,
    _trajectory_key,
)
from POMDPPlanners.utils.action_samplers import DiscreteActionSampler
from POMDPPlanners.utils.logger import get_logger
from POMDPPlanners.utils.random_streams import capture_random_state, restore_random_state

NUM_STEPS = 6


@pytest.fixture(autouse=True)
def _keep_global_random_state():
    state = capture_random_state()
    yield
    restore_random_state(state)


def _use_random_numbers(environment: Environment, draws: int) -> None:
    """Advance the Python, NumPy, torch and native generators."""
    for _ in range(draws):
        random.random()
        np.random.random()
        torch.rand(1)
        environment.initial_state_dist().sample()


class PriorBelief(Belief):
    """Samples the environment's prior and never changes.

    Works for every environment, so these tests do not depend on which belief
    class each one supports.
    """

    def __init__(self, environment: Environment) -> None:
        self.environment = environment

    def update(
        self, action: Any, observation: Any, pomdp: Environment, state: Optional[Any] = None
    ) -> "PriorBelief":
        return self

    def sample(self) -> Any:
        return self.environment.initial_state_dist().sample()[0]


class ScriptedPolicy(Policy):
    """Plays fixed actions after using up ``draws`` random numbers per decision."""

    def __init__(self, environment: Environment, actions: List[Any], draws: int, name: str) -> None:
        self.actions = actions
        self.draws = draws
        self._next = 0
        super().__init__(environment, environment.discount_factor, name)

    def action(self, belief: Belief):
        _use_random_numbers(self.environment, self.draws)
        action = self.actions[self._next % len(self.actions)]
        self._next += 1
        return [action], PolicyRunData(info_variables=[])

    @classmethod
    def get_space_info(cls) -> PolicySpaceInfo:
        return PolicySpaceInfo(action_space=SpaceType.MIXED, observation_space=SpaceType.MIXED)

    @classmethod
    def get_info_variable_names(cls) -> List[str]:
        return []


def _trajectory(history: History) -> List[Any]:
    return [
        (
            _trajectory_key(step.state),
            _trajectory_key(step.next_state),
            _trajectory_key(step.observation),
            step.reward,
        )
        for step in history.history
    ]


def _run_scripted(environment: Environment, draws: int, seed: Optional[int]) -> List[Any]:
    action_rng = np.random.default_rng(0)
    actions = [_random_action(environment, action_rng) for _ in range(NUM_STEPS)]
    history = run_episode(
        environment=environment,
        policy=ScriptedPolicy(environment, actions, draws, f"Scripted_{draws}"),
        initial_belief=PriorBelief(environment),
        num_steps=NUM_STEPS,
        logger=get_logger("test_paired_episodes"),
        seed=seed,
    )
    return _trajectory(history)


def _pomcpow(environment: Any, name: str, n_simulations: int) -> POMCPOW:
    return POMCPOW(
        environment=environment,
        discount_factor=0.95,
        depth=3,
        exploration_constant=1.0,
        k_o=2.0,
        k_a=2.0,
        alpha_o=0.5,
        alpha_a=0.5,
        action_sampler=DiscreteActionSampler(environment.get_actions()),
        name=name,
        n_simulations=n_simulations,
    )


@pytest.mark.parametrize(
    "env_builder", [pytest.param(builder, id=env_id) for env_id, builder in ENV_BUILDERS]
)
def test_same_seed_and_actions_give_the_same_trajectory(env_builder):
    """The planner's use of random numbers must not reach the environment."""
    environment = env_builder()
    light = _run_scripted(environment, draws=0, seed=3)
    heavy = _run_scripted(environment, draws=5, seed=3)
    assert light
    assert light == heavy


def test_different_seeds_give_different_trajectories():
    """Guards the test above against an environment noise that never changes."""
    environment = CartPolePOMDP(discount_factor=0.95, noise_cov=np.eye(4) * 0.1)
    assert _run_scripted(environment, 0, seed=3) != _run_scripted(environment, 0, seed=4)


def test_noise_is_new_at_every_step():
    """Restarting the stream each step must not replay one draw all episode."""
    environment = TigerPOMDP(discount_factor=0.95)
    history = run_episode(
        environment=environment,
        policy=ScriptedPolicy(environment, ["listen"], 0, "Listen"),
        initial_belief=PriorBelief(environment),
        num_steps=60,
        logger=get_logger("test_paired_episodes"),
        seed=0,
    )
    observations = {str(step.observation) for step in history.history if step.action is not None}
    assert len(observations) > 1


def test_unseeded_episode_continues_the_callers_generators():
    """Callers that seed NumPy themselves must keep getting repeatable episodes."""
    environment = TigerPOMDP(discount_factor=0.95)
    runs = []
    for _ in range(2):
        random.seed(8)
        np.random.seed(8)
        runs.append((_run_scripted(environment, 0, seed=None), np.random.random()))
    assert runs[0] == runs[1]


def _create_tasks(tmp_path, env_run_params: List[EnvironmentRunParams]):
    with POMDPSimulator(
        task_manager_config=JoblibConfig(n_jobs=1),
        cache_dir_path=tmp_path,
        experiment_name="paired_episodes",
        no_logs=True,
    ) as simulator:
        tasks, identifiers = simulator._create_simulation_tasks(env_run_params)
    seeds: dict = {}
    for task, identifier in zip(tasks, identifiers):
        assert isinstance(task, EpisodeSimulationTask)
        seeds.setdefault(identifier, []).append(task.seed)
    return tasks, seeds


def _run_params(environment: Any, num_episodes: int) -> EnvironmentRunParams:
    return EnvironmentRunParams(
        environment=environment,
        belief=get_initial_belief(environment, n_particles=5),
        policies=[_pomcpow(environment, "Small", 2), _pomcpow(environment, "Large", 20)],
        num_episodes=num_episodes,
        num_steps=3,
    )


def test_policies_share_seeds_and_episodes_do_not(tmp_path):
    tiger = TigerPOMDP(discount_factor=0.95)
    cartpole = CartPolePOMDP(discount_factor=0.95, noise_cov=np.eye(4) * 0.1)
    tasks, seeds = _create_tasks(tmp_path, [_run_params(tiger, 10), _run_params(cartpole, 10)])

    assert seeds[(tiger.name, "Small")] == seeds[(tiger.name, "Large")]
    assert seeds[(cartpole.name, "Small")] == seeds[(cartpole.name, "Large")]
    distinct = set(seeds[(tiger.name, "Small")]) | set(seeds[(cartpole.name, "Small")])
    assert len(distinct) == 20
    # Sharing a seed must not make two policies share a cache entry.
    assert len({task.get_config_id() for task in tasks}) == 40


def test_simulator_starts_every_policy_from_the_same_states(tmp_path):
    """End to end: real planners, run through the simulator."""
    environment = CartPolePOMDP(discount_factor=0.95, noise_cov=np.eye(4) * 0.1)
    with POMDPSimulator(
        task_manager_config=JoblibConfig(n_jobs=1),
        cache_dir_path=tmp_path,
        experiment_name="paired_episodes",
        no_logs=True,
    ) as simulator:
        results = simulator.simulate_multiple_environments_and_policies_parallel(
            environment_run_params=[_run_params(environment, 4)],
            alpha=0.1,
            confidence_interval_level=0.95,
            n_jobs=1,
        )
    starts = {
        name: [_trajectory_key(history.history[0].state) for history in histories]
        for name, histories in results[environment.name].items()
    }
    assert starts["Small"] == starts["Large"]
    assert len(set(starts["Small"])) > 1


def test_episode_task_repeats_exactly_with_a_native_environment():
    """CartPole samples in C++, which the task used to leave unseeded."""
    environment = CartPolePOMDP(discount_factor=0.95, noise_cov=np.eye(4) * 0.1)
    belief = get_initial_belief(environment, n_particles=10)
    trajectories = []
    for _ in range(2):
        history = EpisodeSimulationTask(
            environment=environment,
            policy=_pomcpow(environment, "POMCPOW", 10),
            initial_belief=belief,
            num_steps=4,
            episode_id=0,
            seed=17,
            episode_number=0,
        ).run()
        assert history is not None
        trajectories.append(_trajectory(history))
    assert trajectories[0] == trajectories[1]


def test_episode_task_leaves_the_callers_generators_alone():
    environment = TigerPOMDP(discount_factor=0.95)
    task = EpisodeSimulationTask(
        environment=environment,
        policy=_pomcpow(environment, "POMCPOW", 2),
        initial_belief=get_initial_belief(environment, n_particles=5),
        num_steps=2,
        episode_id=0,
        seed=17,
        episode_number=0,
    )
    state = capture_random_state()
    expected = (random.random(), np.random.random(), float(torch.rand(1)))
    restore_random_state(state)
    assert task.run() is not None
    assert (random.random(), np.random.random(), float(torch.rand(1))) == expected
