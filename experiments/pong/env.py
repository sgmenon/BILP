"""Deterministic 16x16 single-player Pong environment for cerebellar motor control."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class PongStepInfo:
    """Per-step outcome and motor diagnostic signals."""

    frame: Tensor
    hit: bool
    miss: bool
    ball_x: int
    ball_y: int
    ball_vx: int
    ball_vy: int
    paddle_x: int
    paddle_center: float
    lateral_error: float  # ball_x - paddle_center (positive => move right)


class Pong16x16:
    """16x16 wall-bounce Pong with Left / Stay / Right paddle control."""

    def __init__(
        self,
        *,
        grid_size: int = 16,
        paddle_width: int = 4,
        max_speed: int = 1,
        wall_intensity: float = 0.4,
        paddle_intensity: float = 0.85,
        ball_intensity: float = 1.0,
        seed: int = 42,
    ) -> None:
        if grid_size < 8:
            raise ValueError("grid_size must be at least 8")
        if paddle_width < 2 or paddle_width >= grid_size - 2:
            raise ValueError("paddle_width must fit inside the side walls")
        if max_speed < 1 or max_speed >= grid_size // 2:
            raise ValueError("max_speed must be in [1, grid_size // 2 - 1]")
        self.grid_size = grid_size
        self.paddle_width = paddle_width
        self.max_speed = max_speed
        self.paddle_y = grid_size - 1
        self.min_x = 1
        self.max_x = grid_size - 2
        self.min_y = 1
        self.wall_intensity = wall_intensity
        self.paddle_intensity = paddle_intensity
        self.ball_intensity = ball_intensity
        self.generator = torch.Generator().manual_seed(seed)

        self.ball_x = grid_size // 2
        self.ball_y = 2
        self.ball_vx = 1
        self.ball_vy = 1
        self.paddle_x = (grid_size - paddle_width) // 2
        self.rally = 0
        self.hits = 0
        self.misses = 0
        self.reset()

    @property
    def paddle_center(self) -> float:
        return self.paddle_x + 0.5 * (self.paddle_width - 1)

    def _spawn_ball(self, *, randomize_paddle: bool = False) -> None:
        self.ball_x = int(
            torch.randint(2, self.grid_size - 2, (1,), generator=self.generator).item()
        )
        self.ball_y = int(
            torch.randint(
                2, max(4, self.grid_size // 2), (1,), generator=self.generator
            ).item()
        )
        sx = int(
            torch.randint(1, self.max_speed + 1, (1,), generator=self.generator).item()
        )
        sy = int(
            torch.randint(1, self.max_speed + 1, (1,), generator=self.generator).item()
        )
        self.ball_vx = (
            -sx
            if int(torch.randint(0, 2, (1,), generator=self.generator).item()) == 0
            else sx
        )
        self.ball_vy = sy
        if randomize_paddle:
            max_px = self.max_x - self.paddle_width + 1
            self.paddle_x = int(
                torch.randint(
                    self.min_x, max_px + 1, (1,), generator=self.generator
                ).item()
            )

    def reset(self, *, randomize: bool = True) -> PongStepInfo:
        """Reset ball (and optionally paddle) to start an episode."""
        self.rally = 0
        if randomize:
            self._spawn_ball(randomize_paddle=True)
        else:
            self.ball_x = self.grid_size // 2
            self.ball_y = 2
            self.ball_vx = 1
            self.ball_vy = 1
            self.paddle_x = (self.grid_size - self.paddle_width) // 2
        return self._info(hit=False, miss=False)

    def render(self) -> Tensor:
        """Render the current [grid_size, grid_size] Pong frame."""
        frame = torch.zeros(self.grid_size, self.grid_size, dtype=torch.float32)
        # Static top, left, and right walls (tested by top-down subtractive feedback)
        frame[0, :] = self.wall_intensity
        frame[:, 0] = self.wall_intensity
        frame[:, self.grid_size - 1] = self.wall_intensity
        # Paddle along bottom row
        frame[self.paddle_y, self.paddle_x : self.paddle_x + self.paddle_width] = (
            self.paddle_intensity
        )
        # Moving ball
        frame[self.ball_y, self.ball_x] = self.ball_intensity
        return frame

    def _info(self, *, hit: bool, miss: bool) -> PongStepInfo:
        return PongStepInfo(
            frame=self.render(),
            hit=hit,
            miss=miss,
            ball_x=self.ball_x,
            ball_y=self.ball_y,
            ball_vx=self.ball_vx,
            ball_vy=self.ball_vy,
            paddle_x=self.paddle_x,
            paddle_center=self.paddle_center,
            lateral_error=float(self.ball_x - self.paddle_center),
        )

    def step(self, action: int) -> PongStepInfo:
        """Advance Pong by one frame for action in {-1 (left), 0 (stay), +1 (right)}."""
        if action not in (-1, 0, 1):
            raise ValueError(f"action must be -1, 0, or 1; got {action}")
        max_px = self.max_x - self.paddle_width + 1
        self.paddle_x = max(self.min_x, min(max_px, self.paddle_x + action))

        next_x = self.ball_x + self.ball_vx
        next_y = self.ball_y + self.ball_vy

        # Reflect off side walls (preserve speed magnitude while flipping sign)
        if next_x < self.min_x:
            next_x = self.min_x + (self.min_x - next_x)
            next_x = min(next_x, self.max_x)
            self.ball_vx = abs(self.ball_vx)
        elif next_x > self.max_x:
            next_x = self.max_x - (next_x - self.max_x)
            next_x = max(next_x, self.min_x)
            self.ball_vx = -abs(self.ball_vx)

        # Reflect off top wall
        if next_y < self.min_y:
            next_y = self.min_y + (self.min_y - next_y)
            next_y = min(next_y, self.paddle_y - 1)
            self.ball_vy = abs(self.ball_vy)

        hit = False
        miss = False
        if next_y >= self.paddle_y:
            if self.paddle_x <= next_x < self.paddle_x + self.paddle_width:
                hit = True
                self.hits += 1
                self.rally += 1
                sy = int(
                    torch.randint(
                        1, self.max_speed + 1, (1,), generator=self.generator
                    ).item()
                )
                sx = int(
                    torch.randint(
                        1, self.max_speed + 1, (1,), generator=self.generator
                    ).item()
                )
                self.ball_vy = -sy
                next_y = max(self.min_y, self.paddle_y - sy)
                # Angle bounce based on which side of paddle was struck
                rel_hit = next_x - self.paddle_x
                if rel_hit == 0:
                    self.ball_vx = -sx
                elif rel_hit == self.paddle_width - 1:
                    self.ball_vx = sx
                elif (
                    int(torch.randint(0, 4, (1,), generator=self.generator).item()) == 0
                ):
                    self.ball_vx = -self.ball_vx
            else:
                miss = True
                self.misses += 1
                self.rally = 0
                self._spawn_ball(randomize_paddle=False)
                return self._info(hit=False, miss=True)

        self.ball_x = next_x
        self.ball_y = next_y
        return self._info(hit=hit, miss=miss)
