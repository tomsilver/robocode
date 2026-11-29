"""The contract an environment implements to be evaluated across robot embodiments.

An embodiment-randomized environment draws the robot itself -- link lengths, masses,
servo gains, gripper -- from a pool on each reset. Synthesis sees the ``train`` pool
only; evaluation then switches to a disjoint ``test`` pool, so the reported solve
rate measures transfer to robots the program was never developed against.

The split is switched by a host-side method call and never through ``reset``
options, so it is out of reach of an agent that talks to the environment server.

Implementations must:

* choose the embodiment as a deterministic function of the reset seed within the
  active split, so replaying a seed replays the same robot;
* accept ``options={"embodiment": k}`` in ``reset`` to pin embodiment ``k`` of the
  active split;
* report ``info["embodiment"]`` and ``info["embodiment_split"]`` from both ``reset``
  and ``step`` so a per-episode record carries them.
"""

from __future__ import annotations

import abc
from typing import TypeVar

from robocode.environments.base_env import BaseEnv

_StateType = TypeVar("_StateType")
_ActType = TypeVar("_ActType")

TRAIN_SPLIT = "train"
TEST_SPLIT = "test"


class EmbodimentRandomizedEnv(BaseEnv[_StateType, _ActType], abc.ABC):
    """An environment whose robot embodiment varies across resets."""

    @property
    @abc.abstractmethod
    def embodiment_split(self) -> str:
        """The split resets currently draw from: ``"train"`` or ``"test"``."""

    @property
    @abc.abstractmethod
    def current_embodiment(self) -> int | None:
        """Index, within its split, of the robot built by the latest reset."""

    @property
    @abc.abstractmethod
    def has_test_embodiments(self) -> bool:
        """Whether a held-out test pool is configured."""

    @abc.abstractmethod
    def set_embodiment_split(self, split: str) -> None:
        """Make subsequent resets draw from *split*."""

    @abc.abstractmethod
    def num_embodiments(self, split: str) -> int:
        """The number of embodiments in *split*."""
