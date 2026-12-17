import sys
import types
import warnings

import numpy as np
import torch

if "gym" not in sys.modules:
    _gym = types.ModuleType("gym")
    _gym.Wrapper = object
    _gym.ObservationWrapper = object
    _gym.ActionWrapper = object
    _gym.RewardWrapper = object
    _gym.spaces = types.SimpleNamespace(Box=object, Discrete=object)
    sys.modules["gym"] = _gym
    sys.modules["gym.spaces"] = _gym.spaces

from pfrl.replay_buffer import batch_experiences  # noqa: E402


def test_batch_experiences_ndarray_actions_no_warning():
    experiences = [
        [
            {
                "state": np.zeros(4, dtype=np.float32),
                "action": np.array([float(i), float(i + 1)], dtype=np.float32),
                "reward": 1.0,
                "is_state_terminal": False,
                "next_state": np.ones(4, dtype=np.float32),
                "next_action": None,
            }
        ]
        for i in range(4)
    ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        batch = batch_experiences(experiences, device=torch.device("cpu"), phi=lambda x: x, gamma=0.99)

    assert batch["action"].shape == (4, 2)
    assert not any("Creating a tensor from a list of numpy.ndarrays" in str(w.message) for w in caught)
