# SPDX-License-Identifier: MIT

"""Seeding for every random number generator an episode can draw from.

An episode draws from four kinds of generator: Python's ``random``, NumPy's
global state, torch's default generators, and one generator inside each
compiled ``_native`` module. Seeding only some of them leaves the episode
unreproducible, because a native generator starts from ``std::random_device``.

:class:`EpisodeRandomStreams` also separates the environment's draws from the
planner's. Without that, planners sharing a seed stop sharing the environment's
noise after the first decision, because each planner uses up a different amount
of random numbers.
"""

import random
import sys
from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np
import torch

#: Compiled modules that own a generator, with the name of their seed function.
#: Battleship's module is absent because it draws no random numbers.
NATIVE_SEEDERS: Tuple[Tuple[str, str], ...] = (
    ("POMDPPlanners.core._native", "set_default_seed"),
    ("POMDPPlanners.environments.capture_the_flag_pomdp._native", "set_seed"),
    ("POMDPPlanners.environments.cartpole_pomdp._native", "set_seed"),
    ("POMDPPlanners.environments.chicheck_invaders_pomdp._native", "set_seed"),
    ("POMDPPlanners.environments.firefighting_pomdp._native", "set_seed"),
    ("POMDPPlanners.environments.laser_tag_pomdp._native", "set_seed"),
    ("POMDPPlanners.environments.light_dark_pomdp._native", "set_seed"),
    ("POMDPPlanners.environments.maze_pomdp._native", "set_seed"),
    ("POMDPPlanners.environments.mountain_car_pomdp._native", "set_seed"),
    ("POMDPPlanners.environments.pacman_pomdp._native", "set_seed"),
    ("POMDPPlanners.environments.push_pomdp._native", "set_seed"),
    ("POMDPPlanners.environments.rock_sample_pomdp._native", "set_seed"),
    ("POMDPPlanners.environments.safety_ant_velocity_pomdp._native", "set_seed"),
    ("POMDPPlanners.environments.snake_pomdp._native", "set_seed"),
)

_ENVIRONMENT_STREAM = 0
_PLANNER_STREAM = 1


@dataclass(frozen=True)
class RandomState:
    """Saved state of the generators whose state can be read back."""

    python_state: Any
    numpy_state: Any
    torch_cpu_state: torch.Tensor
    torch_cuda_states: Tuple[torch.Tensor, ...]


def capture_random_state() -> RandomState:
    """Save the Python, NumPy and torch generator states.

    CUDA states are saved only if this process already uses CUDA, because
    reading them would otherwise initialise the device. Native generators are
    left out: their modules expose no way to read the state.

    Returns:
        The saved states, for :func:`restore_random_state`.
    """
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []
    return RandomState(
        python_state=random.getstate(),
        numpy_state=np.random.get_state(),
        torch_cpu_state=torch.get_rng_state(),
        torch_cuda_states=tuple(cuda_states),
    )


def restore_random_state(state: RandomState) -> None:
    """Put back the states saved by :func:`capture_random_state`.

    Args:
        state: The saved states.
    """
    random.setstate(state.python_state)
    np.random.set_state(state.numpy_state)
    torch.set_rng_state(state.torch_cpu_state)
    if state.torch_cuda_states:
        torch.cuda.set_rng_state_all(state.torch_cuda_states)


def seed_all_generators(*entropy: int) -> None:
    """Seed every generator from a tuple of non-negative integers.

    Only native modules that are already imported are seeded. Importing the
    rest would make every episode load every environment.

    Args:
        *entropy: Integers that together identify the stream. Different tuples
            give unrelated streams.

    Example:
        >>> import numpy as np
        >>> from POMDPPlanners.utils.random_streams import seed_all_generators
        >>> seed_all_generators(7, 0)
        >>> first = np.random.random()
        >>> seed_all_generators(7, 0)
        >>> first == np.random.random()
        True
    """
    words = np.random.SeedSequence(entropy).generate_state(4, np.uint32)
    seed = (int(words[0]) << 32) | int(words[1])
    random.seed(seed)
    np.random.seed(words)
    torch.manual_seed(seed)
    for module_name, seeder_name in NATIVE_SEEDERS:
        module = sys.modules.get(module_name)
        if module is not None:
            getattr(module, seeder_name)(seed)


class EpisodeRandomStreams:
    """Gives an episode's environment and planner separate random streams.

    Both streams restart at every step from ``(seed, step)``. The environment's
    noise at a step therefore does not depend on how many random numbers the
    planner, the belief update or earlier steps used.

    Args:
        seed: The episode's seed.
    """

    def __init__(self, seed: int) -> None:
        self.seed = seed

    def use_environment_stream(self, step: int) -> None:
        """Make the following draws come from the environment's stream.

        Args:
            step: 0 for the initial state, ``t + 1`` for the transition of step ``t``.
        """
        seed_all_generators(self.seed, step, _ENVIRONMENT_STREAM)

    def use_planner_stream(self, step: int) -> None:
        """Make the following draws come from the planner's stream.

        Args:
            step: The step last passed to :meth:`use_environment_stream`.
        """
        seed_all_generators(self.seed, step, _PLANNER_STREAM)
