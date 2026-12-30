# SPDX-License-Identifier: MIT

"""Tests for the generators an episode draws from and how they are seeded."""

import importlib
import pkgutil
import random

import numpy as np
import pytest
import torch

import POMDPPlanners
from POMDPPlanners.environments.cartpole_pomdp import CartPolePOMDP
from POMDPPlanners.utils.random_streams import (
    NATIVE_SEEDERS,
    EpisodeRandomStreams,
    capture_random_state,
    restore_random_state,
    seed_all_generators,
)


@pytest.fixture(autouse=True)
def _keep_global_random_state():
    state = capture_random_state()
    yield
    restore_random_state(state)


@pytest.fixture(name="native_env")
def _native_env() -> CartPolePOMDP:
    """An environment whose transition noise comes from a native generator."""
    return CartPolePOMDP(discount_factor=0.95, noise_cov=np.eye(4) * 0.1)


def _draw_from_every_generator(env: CartPolePOMDP) -> tuple:
    next_state = env.sample_next_state(np.zeros(4), env.get_actions()[0])
    return (
        random.random(),
        float(np.random.random()),
        float(torch.rand(1)),
        tuple(np.asarray(next_state, dtype=float).ravel()),
    )


def test_every_native_module_with_a_generator_is_seeded():
    """A new native module that is not registered would leave its draws unseeded."""
    found = set()
    for module_info in pkgutil.walk_packages(
        POMDPPlanners.__path__, "POMDPPlanners.", onerror=lambda _: None
    ):
        if module_info.name.endswith("._native") and ".tests." not in module_info.name:
            module = importlib.import_module(module_info.name)
            for seeder in ("set_seed", "set_default_seed"):
                if hasattr(module, seeder):
                    found.add((module_info.name, seeder))
    assert found == set(NATIVE_SEEDERS)


def test_same_entropy_repeats_every_generator(native_env):
    seed_all_generators(11, 3)
    first = _draw_from_every_generator(native_env)
    seed_all_generators(11, 3)
    assert _draw_from_every_generator(native_env) == first


@pytest.mark.parametrize("other", [(12, 3), (11, 4), (3, 11)])
def test_different_entropy_changes_every_generator(native_env, other):
    seed_all_generators(11, 3)
    first = _draw_from_every_generator(native_env)
    seed_all_generators(*other)
    second = _draw_from_every_generator(native_env)
    assert all(a != b for a, b in zip(first, second))


def test_environment_stream_ignores_earlier_draws(native_env):
    """This is what keeps two planners on the same environment noise."""
    streams = EpisodeRandomStreams(seed=5)
    streams.use_environment_stream(2)
    expected = _draw_from_every_generator(native_env)

    streams.use_planner_stream(1)
    for _ in range(7):
        _draw_from_every_generator(native_env)
    streams.use_environment_stream(2)
    assert _draw_from_every_generator(native_env) == expected


def test_environment_and_planner_streams_differ(native_env):
    """Equal streams would let a planner foresee the noise it is about to face."""
    streams = EpisodeRandomStreams(seed=5)
    streams.use_environment_stream(2)
    environment_draws = _draw_from_every_generator(native_env)
    streams.use_planner_stream(2)
    planner_draws = _draw_from_every_generator(native_env)
    assert all(a != b for a, b in zip(environment_draws, planner_draws))


def test_captured_state_is_restored():
    state = capture_random_state()
    expected = (random.random(), np.random.random(), float(torch.rand(1)))
    seed_all_generators(99)
    restore_random_state(state)
    assert (random.random(), np.random.random(), float(torch.rand(1))) == expected


def test_cuda_state_is_restored_when_cuda_is_in_use(monkeypatch):
    """An episode must not reset the CUDA noise of the code that called it."""
    cuda_states = [torch.tensor([1], dtype=torch.uint8), torch.tensor([2], dtype=torch.uint8)]
    restored = []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: cuda_states)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", restored.extend)
    restore_random_state(capture_random_state())
    assert restored == cuda_states


def test_capturing_state_does_not_initialise_cuda(monkeypatch):
    def _fail():
        raise AssertionError("reading the CUDA state would initialise the device")

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", _fail)
    restore_random_state(capture_random_state())
