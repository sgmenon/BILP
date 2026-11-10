"""Visualization and GIF animation generator for cerebellar predictive network."""

from __future__ import annotations

import os
import sys
from argparse import ArgumentParser
from pathlib import Path

sys.path.insert(0, os.path.abspath("."))

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import Tensor

from experiments.moving_dot.cerebellar_network import (
    CerebellarMovingDotPredictor,
    CerebellarRecord,
)
from experiments.moving_dot.shallow import sample_trajectory


def generate_prediction_gif(
    model: CerebellarMovingDotPredictor,
    trajectory: list[Tensor],
    output_path: Path,
    *,
    duration_ms: int = 350,
    save_frames_dir: Path | None = None,
) -> Path:
    """Render an 8-panel visual animation comparing sensory prediction and internal sheets.

    Top Row:
        - Current Frame x[t]
        - Predicted Next Frame x̂[t+1]
        - Actual Next Frame x[t+1]
        - Prediction Error |x̂[t+1] - x[t+1]|

    Bottom Row:
        - Physical Sensory Motion Δx[t+1] (Arrival=Blue, Departure=Red)
        - L2 Spatio-Temporal Embedding Sheet
        - Lg Cerebellar Granule Sheet
        - Lp Purkinje Microzone Channel Readout
    """
    grid_size = model.grid_size
    embed_side = model.embedding_side
    granule_side = model.granule_side

    # Execute trajectory
    records: list[CerebellarRecord] = []
    frames: list[Tensor] = []
    model.prime_state(trajectory[0])

    for t in range(1, len(trajectory)):
        rec = model.forward(trajectory[t])
        records.append(rec)
        frames.append(trajectory[t])

    if save_frames_dir is not None:
        save_frames_dir.mkdir(parents=True, exist_ok=True)

    rendered_images: list[Image.Image] = []

    for t in range(len(records) - 1):
        fig, axes = plt.subplots(2, 4, figsize=(14, 7))
        fig.patch.set_facecolor("#121212")

        curr_f = frames[t].cpu()
        next_f = frames[t + 1].cpu()
        rec_curr = records[t]

        curr_img = curr_f.numpy()
        next_img = next_f.numpy()
        pred_next_img = (
            model.predict_next_frame(curr_f, rec_curr.predicted_velocity_l0)
            .cpu()
            .numpy()
        )
        err_img = np.abs(pred_next_img - next_img)
        true_delta = (next_f - curr_f).numpy()

        l2_2d = rec_curr.embedding_l2.view(embed_side, embed_side).cpu().numpy()
        lg_2d = rec_curr.granule_lg.view(granule_side, granule_side).cpu().numpy()
        lp_1d = rec_curr.purkinje_lp.cpu().numpy()

        # 1. Current Frame
        ax = axes[0, 0]
        ax.imshow(curr_img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        curr_loc = curr_f.argmax().item()
        ax.set_title(
            f"Current Frame x[t]\n(t={t}, Dot @ {curr_loc})",
            color="#4CAF50",
            fontsize=11,
            pad=4,
        )
        ax.set_xticks(range(grid_size))
        ax.set_yticks(range(grid_size))
        ax.tick_params(colors="#888888", labelsize=8)

        # 2. Predicted Next Frame
        ax = axes[0, 1]
        ax.imshow(pred_next_img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(
            "PREDICTED Frame x̂[t+1]\n(Model Imagination)",
            color="#00E5FF",
            fontsize=11,
            pad=4,
        )
        ax.set_xticks(range(grid_size))
        ax.set_yticks(range(grid_size))
        ax.tick_params(colors="#888888", labelsize=8)

        # 3. Actual Next Frame
        ax = axes[0, 2]
        ax.imshow(next_img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        next_loc = next_f.argmax().item()
        ax.set_title(
            f"ACTUAL Next Frame x[t+1]\n(Sensory Arrival @ {next_loc})",
            color="#76FF03",
            fontsize=11,
            pad=4,
        )
        ax.set_xticks(range(grid_size))
        ax.set_yticks(range(grid_size))
        ax.tick_params(colors="#888888", labelsize=8)

        # 4. Prediction Error
        ax = axes[0, 3]
        ax.imshow(err_img, cmap="hot", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(
            f"Prediction Error |x̂ - x|\n(MAE = {err_img.mean():.4f})",
            color="#FF5252",
            fontsize=11,
            pad=4,
        )
        ax.set_xticks(range(grid_size))
        ax.set_yticks(range(grid_size))
        ax.tick_params(colors="#888888", labelsize=8)

        # 5. Physical Sensory Motion
        ax = axes[1, 0]
        ax.imshow(true_delta, cmap="bwr", vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(
            "Sensory Motion Δx\n(Blue=Arrival, Red=Departure)",
            color="#E0E0E0",
            fontsize=10,
            pad=4,
        )
        ax.set_xticks(range(grid_size))
        ax.set_yticks(range(grid_size))
        ax.tick_params(colors="#888888", labelsize=8)

        # 6. L2 Embedding Sheet
        ax = axes[1, 1]
        ax.imshow(l2_2d, cmap="plasma", interpolation="nearest")
        ax.set_title(
            f"L2 Embedding Sheet ({embed_side}x{embed_side})\n(Max: {l2_2d.max():.3f})",
            color="#E0E0E0",
            fontsize=10,
            pad=4,
        )
        ax.axis("off")

        # 7. Granule Sheet Lg
        ax = axes[1, 2]
        ax.imshow(lg_2d, cmap="viridis", interpolation="nearest")
        active_lg = (lg_2d > 0).sum()
        ax.set_title(
            f"Granule Sheet Lg ({granule_side}x{granule_side})\n(Active: {active_lg}/{model.granule_size})",
            color="#E0E0E0",
            fontsize=10,
            pad=4,
        )
        ax.axis("off")

        # 8. Purkinje Lp Channel Readout
        ax = axes[1, 3]
        ax.set_facecolor("#1a1a1a")
        ax.bar(range(len(lp_1d)), lp_1d, color="#BB86FC", width=0.8)
        ax.set_ylim(0, max(0.05, float(lp_1d.max()) * 1.2))
        ax.set_title(
            f"Purkinje Lp (1D Microzones)\n(Event Signal, Mean: {lp_1d.mean():.4f})",
            color="#E0E0E0",
            fontsize=10,
            pad=4,
        )
        ax.tick_params(colors="#888888", labelsize=8)
        ax.set_xlabel("Microzone Channel", color="#888888", fontsize=8)

        plt.tight_layout()
        fig.canvas.draw()
        img = Image.frombytes(
            "RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()
        ).convert("RGB")

        if save_frames_dir is not None:
            img.save(save_frames_dir / f"frame_{t:04d}.png")

        rendered_images.append(img)
        plt.close(fig)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered_images[0].save(
        output_path,
        save_all=True,
        append_images=rendered_images[1:],
        duration=duration_ms,
        loop=0,
    )
    return output_path


def main() -> None:
    parser = ArgumentParser(
        description="Train cerebellar predictive network and render visual trajectory animation GIF."
    )
    parser.add_argument("--grid-size", type=int, default=4, help="Grid side dimension")
    parser.add_argument(
        "--embedding-side",
        type=int,
        default=6,
        help="2D side length of L2 embedding sheet (e.g. 6 -> 36 units)",
    )
    parser.add_argument(
        "--granule-side",
        type=int,
        default=12,
        help="2D side length of Lg granule expansion sheet (e.g. 12 -> 144 units)",
    )
    parser.add_argument(
        "--connectivity-ratio",
        type=float,
        default=1.0,
        help="Sparse connectivity ratio",
    )
    parser.add_argument(
        "--kp",
        type=float,
        default=1.5e-3,
        help="Controller proportional gain Kp",
    )
    parser.add_argument(
        "--ki",
        type=float,
        default=1.5e-4,
        help="Controller integral gain Ki",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.05,
        help="Weight learning rate",
    )
    parser.add_argument(
        "--calibration-quantile",
        type=float,
        default=0.65,
        help="Gate calibration quantile",
    )
    parser.add_argument(
        "--observations",
        type=int,
        default=3000,
        help="Self-supervised training steps before visualization",
    )
    parser.add_argument(
        "--trajectory-length",
        type=int,
        default=25,
        help="Number of animation frames in test trajectory",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=350,
        help="Milliseconds per frame in GIF animation",
    )
    parser.add_argument(
        "--output-gif",
        type=Path,
        default=Path("artifacts/cerebellar_prediction.gif"),
        help="Output GIF path",
    )
    parser.add_argument(
        "--save-frames-dir",
        type=Path,
        default=None,
        help="Optional directory to save individual PNG frames",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--device", type=str, default="cpu", help="Compute device ('cpu' or 'cuda')"
    )

    args = parser.parse_args()

    print(
        f"Initializing CerebellarMovingDotPredictor ({args.grid_size}x{args.grid_size})..."
    )
    model = CerebellarMovingDotPredictor(
        grid_size=args.grid_size,
        embedding_side=args.embedding_side,
        granule_side=args.granule_side,
        connectivity_ratio=args.connectivity_ratio,
        weight_learning_rate=args.learning_rate,
        bias_proportional_gain=args.kp,
        bias_integral_gain=args.ki,
        seed=args.seed,
    ).to(args.device)

    # Calibration
    calib_gen = torch.Generator().manual_seed(args.seed + 10)
    calib_scenes = [
        torch.stack(sample_trajectory(calib_gen, args.grid_size, 6), dim=0)
        for _ in range(32)
    ]
    print(f"Calibrating biases with quantile={args.calibration_quantile:.2f}...")
    model.calibrate(calib_scenes, quantile=args.calibration_quantile)

    # Online Training
    print(f"Training online for {args.observations} observation steps...")
    train_gen = torch.Generator().manual_seed(args.seed + 100)
    current_traj: list[Tensor] = []
    traj_idx = 0
    prev_rec: CerebellarRecord | None = None

    for step in range(1, args.observations + 1):
        if traj_idx + 1 >= len(current_traj):
            current_traj = sample_trajectory(train_gen, args.grid_size, 14)
            traj_idx = 0
            model.prime_state(current_traj[0])
            prev_rec = None

        frame = current_traj[traj_idx + 1]
        traj_idx += 1
        rec = model.forward(frame)

        if prev_rec is not None:
            model.correct(prev_rec, rec.velocity_l0)

        prev_rec = rec

    print(f"Generating test trajectory of length {args.trajectory_length}...")
    test_gen = torch.Generator().manual_seed(args.seed + 999)
    test_trajectory = sample_trajectory(
        test_gen, args.grid_size, args.trajectory_length
    )

    print(f"Rendering animated visualization to {args.output_gif}...")
    saved_path = generate_prediction_gif(
        model,
        test_trajectory,
        args.output_gif,
        duration_ms=args.duration,
        save_frames_dir=args.save_frames_dir,
    )
    print(f"Successfully generated animated GIF: {saved_path}")


if __name__ == "__main__":
    main()
