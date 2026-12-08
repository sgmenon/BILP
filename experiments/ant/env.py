"""MuJoCo Ant-v5 proprioceptive wrapper with paired [+, -] opponent encoding."""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
from torch import Tensor

_ANT_OBS_SCALES = torch.tensor(
    [
        0.5,  # 0: torso z (shifted around 0.55)
        1.0,
        1.0,
        1.0,
        1.0,  # 1..4: torso orientation quaternion
        1.5,
        1.5,
        1.5,
        1.5,
        1.5,
        1.5,
        1.5,
        1.5,  # 5..12: 8 joint angles
        3.0,
        3.0,
        3.0,  # 13..15: torso linear velocities vx, vy, vz
        6.0,
        6.0,
        6.0,  # 16..18: torso angular velocities wx, wy, wz
        6.0,
        6.0,
        6.0,
        6.0,
        6.0,
        6.0,
        6.0,
        6.0,  # 19..26: 8 joint angular velocities
    ],
    dtype=torch.float32,
)


def encode_ant_proprioception(obs: np.ndarray | Tensor) -> Tensor:
    """Encode 27-D Ant proprioception into 54 non-negative paired [+, -] channels."""
    raw = torch.as_tensor(obs, dtype=torch.float32).flatten()
    if raw.numel() != 27:
        raise ValueError(f"Expected 27-D Ant observation, got {raw.numel()}")
    centered = raw.clone()
    centered[0] = centered[0] - 0.55
    scaled = torch.tanh(centered / _ANT_OBS_SCALES)
    pos = torch.relu(scaled)
    neg = torch.relu(-scaled)
    paired = torch.empty(54, dtype=torch.float32)
    paired[0::2] = pos
    paired[1::2] = neg
    return paired


def encode_ant_unit(obs: np.ndarray | Tensor) -> Tensor:
    """Encode 27-D Ant proprioception into [0, 1] unit channels for L_par0."""
    raw = torch.as_tensor(obs, dtype=torch.float32).flatten()
    if raw.numel() != 27:
        raise ValueError(f"Expected 27-D Ant observation, got {raw.numel()}")
    centered = raw.clone()
    centered[0] = centered[0] - 0.55
    scaled = torch.tanh(centered / _ANT_OBS_SCALES)
    return 0.5 * (1.0 + scaled)


@dataclass(frozen=True)
class AntStepInfo:
    """Single MuJoCo Ant step record with prioritized reward decomposition."""

    obs_encoded: Tensor
    obs_unit: Tensor
    raw_obs: Tensor
    reward: float
    reward_survive: float
    reward_forward: float
    reward_ctrl: float
    x_velocity: float
    x_position: float
    torso_z: float
    terminated: bool
    truncated: bool
    done: bool


class AntEnvWrapper:
    """Gymnasium Ant-v5 wrapper exposing 27-D proprioception and floor friction shifts."""

    def __init__(
        self,
        *,
        max_episode_steps: int = 1000,
        friction: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.env = gym.make(
            "Ant-v5",
            include_cfrc_ext_in_observation=False,
            max_episode_steps=max_episode_steps,
        )
        self.max_episode_steps = max_episode_steps
        self.seed = seed
        self._base_friction = np.array(
            self.env.unwrapped.model.geom_friction[0], dtype=np.float64
        ).copy()
        self.friction = float(friction)
        self.set_friction(self.friction)

    def set_friction(self, friction: float) -> None:
        """Set floor sliding friction coefficient (geom 0, axis 0)."""
        if friction <= 0.0:
            raise ValueError(f"friction must be positive, got {friction}")
        self.friction = float(friction)
        geom_friction = self.env.unwrapped.model.geom_friction
        geom_friction[0, 0] = self.friction
        geom_friction[0, 1] = self._base_friction[1]
        geom_friction[0, 2] = self._base_friction[2]

    def reset(self, *, seed: int | None = None) -> AntStepInfo:
        obs, _ = self.env.reset(seed=seed)
        raw = torch.as_tensor(obs, dtype=torch.float32).flatten()
        return AntStepInfo(
            obs_encoded=encode_ant_proprioception(raw),
            obs_unit=encode_ant_unit(raw),
            raw_obs=raw,
            reward=0.0,
            reward_survive=1.0,
            reward_forward=0.0,
            reward_ctrl=0.0,
            x_velocity=0.0,
            x_position=0.0,
            torso_z=float(raw[0].item()),
            terminated=False,
            truncated=False,
            done=False,
        )

    def step(self, action: np.ndarray | Tensor) -> AntStepInfo:
        act_arr = np.clip(
            np.asarray(
                action.detach().cpu().numpy() if isinstance(action, Tensor) else action,
                dtype=np.float32,
            ),
            -1.0,
            1.0,
        )
        obs, reward, terminated, truncated, info = self.env.step(act_arr)
        raw = torch.as_tensor(obs, dtype=torch.float32).flatten()
        return AntStepInfo(
            obs_encoded=encode_ant_proprioception(raw),
            obs_unit=encode_ant_unit(raw),
            raw_obs=raw,
            reward=float(reward),
            reward_survive=float(
                info.get("reward_survive", 0.0 if terminated else 1.0)
            ),
            reward_forward=float(info.get("reward_forward", 0.0)),
            reward_ctrl=float(info.get("reward_ctrl", 0.0)),
            x_velocity=float(info.get("x_velocity", 0.0)),
            x_position=float(info.get("x_position", 0.0)),
            torso_z=float(raw[0].item()),
            terminated=bool(terminated),
            truncated=bool(truncated),
            done=bool(terminated or truncated),
        )

    def close(self) -> None:
        self.env.close()
