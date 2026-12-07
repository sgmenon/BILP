"""Deterministic 16x16 single-player Pong environment for collicular and cerebellar motor control."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


def advance_discrete_ball_step(
    ball_x: int,
    ball_y: int,
    ball_vx: int,
    ball_vy: int,
    *,
    min_x: int,
    max_x: int,
    min_y: int,
    paddle_y: int,
    wall_hold: int = 0,
    wall_damp_ticks: int = 1,
) -> tuple[int, int, int, int, int]:
    """Advance ball by one integer step with damped side-wall bounces to break corner cycles."""
    if wall_hold > 0:
        next_x = ball_x
        next_wall_hold = wall_hold - 1
    else:
        next_x = ball_x + ball_vx
        next_wall_hold = 0
    next_y = ball_y + ball_vy
    vx = ball_vx
    vy = ball_vy

    if next_x < min_x:
        next_x = min_x if wall_damp_ticks > 0 else min(max_x, min_x + (min_x - next_x))
        vx = abs(vx)
        next_wall_hold = wall_damp_ticks
    elif next_x > max_x:
        next_x = max_x if wall_damp_ticks > 0 else max(min_x, max_x - (next_x - max_x))
        vx = -abs(vx)
        next_wall_hold = wall_damp_ticks

    if next_y < min_y:
        next_y = (
            min_y
            if wall_damp_ticks > 0
            else min(paddle_y - 1, min_y + (min_y - next_y))
        )
        vy = abs(vy)

    return next_x, next_y, vx, vy, next_wall_hold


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
    score: int = 0
    misses: int = 0
    impact_error: float = 0.0
    paddle_vx: float = 0.0


class Pong16x16:
    """16x16 wall-bounce Pong with Left / Stay / Right paddle control."""

    def __init__(
        self,
        *,
        grid_size: int = 16,
        paddle_width: int = 2,
        max_speed: int = 1,
        wall_intensity: float = 0.4,
        paddle_intensity: float = 0.85,
        ball_intensity: float = 1.0,
        physics: bool = False,
        wall_damp_ticks: int = 1,
        paddle_damping: float = 0.75,
        paddle_accel: float = 0.45,
        paddle_slip: float = 0.0,
        seed: int = 42,
    ) -> None:
        if grid_size < 8:
            raise ValueError("grid_size must be at least 8")
        if paddle_width < 2 or paddle_width >= grid_size - 2:
            raise ValueError("paddle_width must fit inside the side walls")
        if max_speed < 1 or max_speed >= grid_size // 2:
            raise ValueError("max_speed must be in [1, grid_size // 2 - 1]")
        if wall_damp_ticks < 0:
            raise ValueError("wall_damp_ticks must be non-negative")
        if not (0.0 <= paddle_slip < 1.0):
            raise ValueError("paddle_slip must be in [0.0, 1.0)")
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
        self.physics = physics
        self.wall_damp_ticks = int(wall_damp_ticks)
        self.paddle_damping = paddle_damping
        self.paddle_accel = paddle_accel
        self.paddle_slip = float(paddle_slip)
        self.generator = torch.Generator().manual_seed(seed)

        self.ball_x = grid_size // 2
        self.ball_y = 2
        self.ball_vx = 1
        self.ball_vy = 1
        self.wall_hold = 0
        self.paddle_x = (grid_size - paddle_width) // 2
        self.ball_xf = float(self.ball_x)
        self.ball_yf = float(self.ball_y)
        self.ball_vxf = float(self.ball_vx)
        self.ball_vyf = float(self.ball_vy)
        self.paddle_xf = float(self.paddle_x)
        self.paddle_vx = 0.0
        self.rally = 0
        self.hits = 0
        self.misses = 0
        self.reset()

    @property
    def paddle_center(self) -> float:
        px = self.paddle_xf if self.physics else float(self.paddle_x)
        return px + 0.5 * (self.paddle_width - 1)

    def _sync_continuous_ball(self) -> None:
        self.ball_xf = float(self.ball_x)
        self.ball_yf = float(self.ball_y)
        self.ball_vxf = float(self.ball_vx)
        self.ball_vyf = float(self.ball_vy)

    def _spawn_ball(self, *, randomize_paddle: bool = False) -> None:
        self.ball_x = int(
            torch.randint(2, self.grid_size - 2, (1,), generator=self.generator).item()
        )
        self.ball_y = int(torch.randint(2, 4, (1,), generator=self.generator).item())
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
        self.wall_hold = 0
        self._sync_continuous_ball()
        if randomize_paddle:
            max_px = self.max_x - self.paddle_width + 1
            self.paddle_x = int(
                torch.randint(
                    self.min_x, max_px + 1, (1,), generator=self.generator
                ).item()
            )
            self.paddle_xf = float(self.paddle_x)
            self.paddle_vx = 0.0

    def reset(self, *, randomize: bool = True) -> PongStepInfo:
        """Reset ball (and optionally paddle) to start an episode."""
        self.rally = 0
        self.wall_hold = 0
        self.paddle_vx = 0.0
        if randomize:
            self._spawn_ball(randomize_paddle=True)
        else:
            self.ball_x = self.grid_size // 2
            self.ball_y = 2
            self.ball_vx = 1
            self.ball_vy = 1
            self.paddle_x = (self.grid_size - self.paddle_width) // 2
            self.paddle_xf = float(self.paddle_x)
            self._sync_continuous_ball()
        return self._info(hit=False, miss=False)

    def render(self) -> Tensor:
        """Render the current [grid_size, grid_size] Pong frame."""
        frame = torch.zeros(self.grid_size, self.grid_size, dtype=torch.float32)
        frame[0, :] = self.wall_intensity
        frame[:, 0] = self.wall_intensity
        frame[:, self.grid_size - 1] = self.wall_intensity
        frame[self.paddle_y, self.paddle_x : self.paddle_x + self.paddle_width] = (
            self.paddle_intensity
        )
        frame[self.ball_y, self.ball_x] = self.ball_intensity
        return frame

    def _info(
        self,
        *,
        hit: bool,
        miss: bool,
        impact_error: float = 0.0,
    ) -> PongStepInfo:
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
            score=self.hits,
            misses=self.misses,
            impact_error=float(impact_error),
            paddle_vx=float(self.paddle_vx),
        )

    def _bounce_ball_off_paddle(self, impact_error: float) -> int:
        """Apply upward rebound and clean angle deflection on paddle impact; returns next_y."""
        sy = int(
            torch.randint(1, self.max_speed + 1, (1,), generator=self.generator).item()
        )
        sx = int(
            torch.randint(1, self.max_speed + 1, (1,), generator=self.generator).item()
        )
        self.ball_vy = -sy
        next_y = max(self.min_y, self.paddle_y - sy)
        if impact_error < -0.25:
            self.ball_vx = -sx
        elif impact_error > 0.25:
            self.ball_vx = sx
        elif int(torch.randint(0, 4, (1,), generator=self.generator).item()) == 0:
            self.ball_vx = -self.ball_vx
        return next_y

    def step(self, action: int) -> PongStepInfo:
        """Advance Pong by one frame for action in {-1 (left), 0 (stay), +1 (right)}."""
        if action not in (-1, 0, 1):
            raise ValueError(f"action must be -1, 0, or 1; got {action}")
        effective_action = action
        if action != 0 and self.paddle_slip > 0.0:
            if (
                float(torch.rand((), generator=self.generator).item())
                < self.paddle_slip
            ):
                effective_action = 0
        if self.physics:
            return self._step_physics(effective_action)

        max_px = self.max_x - self.paddle_width + 1
        self.paddle_x = max(self.min_x, min(max_px, self.paddle_x + effective_action))

        next_x, next_y, self.ball_vx, self.ball_vy, self.wall_hold = (
            advance_discrete_ball_step(
                self.ball_x,
                self.ball_y,
                self.ball_vx,
                self.ball_vy,
                min_x=self.min_x,
                max_x=self.max_x,
                min_y=self.min_y,
                paddle_y=self.paddle_y,
                wall_hold=self.wall_hold,
                wall_damp_ticks=self.wall_damp_ticks,
            )
        )

        hit = False
        miss = False
        impact_error = 0.0
        if next_y >= self.paddle_y:
            impact_error = float(next_x - self.paddle_center)
            if self.paddle_x <= next_x < self.paddle_x + self.paddle_width:
                hit = True
                self.hits += 1
                self.rally += 1
                next_y = self._bounce_ball_off_paddle(impact_error)
            else:
                miss = True
                self.misses += 1
                self.rally = 0
                self._spawn_ball(randomize_paddle=False)
                return self._info(hit=False, miss=True, impact_error=impact_error)

        self.ball_x = next_x
        self.ball_y = next_y
        self._sync_continuous_ball()
        return self._info(hit=hit, miss=miss, impact_error=impact_error)

    def _step_physics(self, action: int) -> PongStepInfo:
        """Paddle inertia/drag + wobble-free straight-line integer ball with wall damping."""
        max_px = float(self.max_x - self.paddle_width + 1)
        self.paddle_vx = max(
            -1.5,
            min(
                1.5,
                self.paddle_damping * self.paddle_vx
                + self.paddle_accel * float(action),
            ),
        )
        new_px = self.paddle_xf + self.paddle_vx
        if new_px < float(self.min_x):
            new_px = float(self.min_x)
            self.paddle_vx = 0.0
        elif new_px > max_px:
            new_px = max_px
            self.paddle_vx = 0.0
        self.paddle_xf = new_px
        self.paddle_x = max(self.min_x, min(int(max_px), int(round(self.paddle_xf))))

        next_x, next_y, self.ball_vx, self.ball_vy, self.wall_hold = (
            advance_discrete_ball_step(
                self.ball_x,
                self.ball_y,
                self.ball_vx,
                self.ball_vy,
                min_x=self.min_x,
                max_x=self.max_x,
                min_y=self.min_y,
                paddle_y=self.paddle_y,
                wall_hold=self.wall_hold,
                wall_damp_ticks=self.wall_damp_ticks,
            )
        )

        hit = False
        miss = False
        impact_error = 0.0
        if next_y >= self.paddle_y:
            impact_error = float(next_x - self.paddle_center)
            if (
                self.paddle_xf - 0.5
                <= float(next_x)
                <= self.paddle_xf + self.paddle_width - 0.5
            ):
                hit = True
                self.hits += 1
                self.rally += 1
                next_y = self._bounce_ball_off_paddle(impact_error)
            else:
                miss = True
                self.misses += 1
                self.rally = 0
                self._spawn_ball(randomize_paddle=False)
                return self._info(hit=False, miss=True, impact_error=impact_error)

        self.ball_x = next_x
        self.ball_y = next_y
        self._sync_continuous_ball()
        return self._info(hit=hit, miss=miss, impact_error=impact_error)
