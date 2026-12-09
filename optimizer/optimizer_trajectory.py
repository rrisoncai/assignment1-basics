from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 7
    num_samples: int = 1024
    batch_size: int = 128
    noise_std: float = 0.01
    steps: int = 100
    grid_points: int = 180
    lr: float = 1e-1
    output: Path = Path("optimizer/optimizer_trajectory.png")


@dataclass(frozen=True)
class OptimizerSpec:
    name: str
    color: str
    factory: Callable[[list[torch.nn.Parameter]], torch.optim.Optimizer]


def parse_args() -> ExperimentConfig:
    parser = argparse.ArgumentParser(
        description="Visualize optimizer trajectories while fitting a nonlinear two-parameter function."
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--noise-std", type=float, default=0.35)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--grid-points", type=int, default=180)
    parser.add_argument("--lr", type=float, default=1e-1)
    parser.add_argument("--output", type=Path, default=Path("optimizer/optimizer_trajectory.png"))
    args = parser.parse_args()
    return ExperimentConfig(
        seed=args.seed,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        noise_std=args.noise_std,
        steps=args.steps,
        grid_points=args.grid_points,
        lr=args.lr,
        output=args.output,
    )


def make_dataset(config: ExperimentConfig) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    generator = torch.Generator().manual_seed(config.seed)
    true_a = 2
    true_b = 2

    x = torch.empty(config.num_samples).uniform_(-3.0, 3.0, generator=generator)
    noise = config.noise_std * torch.randn(config.num_samples, generator=generator)
    y = predict_torch(torch.tensor(true_a), torch.tensor(true_b), x) + noise
    return x, y, true_a, true_b


def make_optimizer_specs(lr: float) -> list[OptimizerSpec]:
    return [
        OptimizerSpec(
            name="SGD",
            color="#1f77b4",
            factory=lambda params: torch.optim.SGD(params, lr=lr),
        ),
        OptimizerSpec(
            name="Momentum",
            color="#ff7f0e",
            factory=lambda params: torch.optim.SGD(params, lr=lr, momentum=0.9),
        ),
        OptimizerSpec(
            name="Adagrad",
            color="#2ca02c",
            factory=lambda params: torch.optim.Adagrad(params, lr=lr),
        ),
        OptimizerSpec(
            name="RMSprop",
            color="#d62728",
            factory=lambda params: torch.optim.RMSprop(params, lr=lr, alpha=0.9),
        ),
        OptimizerSpec(
            name="Adam",
            color="#9467bd",
            factory=lambda params: torch.optim.Adam(params, lr=lr),
        ),
    ]


def predict_torch(a: torch.Tensor, b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.tanh(a * x) + 0.28 * torch.sin(b * x) / (1.0 + 0.15 * x.square())


def predict_numpy(a: np.ndarray, b: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.tanh(a * x) + 0.28 * np.sin(b * x) / (1.0 + 0.15 * np.square(x))


def mse_loss(a: torch.Tensor, b: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    prediction = predict_torch(a, b, x)
    return torch.mean((prediction - y) ** 2)


def make_batch_schedule(config: ExperimentConfig) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(config.seed + 1)
    return [
        torch.randint(0, config.num_samples, (config.batch_size,), generator=generator)
        for _ in range(config.steps)
    ]


def run_optimizer(
    spec: OptimizerSpec,
    x: torch.Tensor,
    y: torch.Tensor,
    batch_schedule: list[torch.Tensor],
    steps: int,
    init_a: float,
    init_b: float,
) -> dict[str, np.ndarray]:
    a = torch.nn.Parameter(torch.tensor(init_a, dtype=torch.float32))
    b = torch.nn.Parameter(torch.tensor(init_b, dtype=torch.float32))
    optimizer = spec.factory([a, b])

    trajectory = [(float(a.detach()), float(b.detach()))]
    losses = [float(mse_loss(a, b, x, y).detach())]

    for batch_indices in batch_schedule[:steps]:
        batch_x = x[batch_indices]
        batch_y = y[batch_indices]

        optimizer.zero_grad()
        loss = mse_loss(a, b, batch_x, batch_y)
        loss.backward()
        optimizer.step()

        trajectory.append((float(a.detach()), float(b.detach())))
        losses.append(float(mse_loss(a, b, x, y).detach()))

    return {
        "name": spec.name,
        "color": spec.color,
        "trajectory": np.asarray(trajectory),
        "losses": np.asarray(losses),
    }


def build_loss_surface(
    x: np.ndarray,
    y: np.ndarray,
    trajectories: list[dict[str, np.ndarray]],
    true_a: float,
    true_b: float,
    grid_points: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_points = np.vstack(
        [np.array([[true_a, true_b]], dtype=np.float64)]
        + [result["trajectory"] for result in trajectories]
    )
    a_min, b_min = all_points.min(axis=0)
    a_max, b_max = all_points.max(axis=0)

    a_pad = max(0.6, 0.25 * (a_max - a_min))
    b_pad = max(0.6, 0.25 * (b_max - b_min))
    a_values = np.linspace(a_min - a_pad, a_max + a_pad, grid_points)
    b_values = np.linspace(b_min - b_pad, b_max + b_pad, grid_points)
    a_grid, b_grid = np.meshgrid(a_values, b_values)

    prediction_grid = predict_numpy(a_grid[..., None], b_grid[..., None], x[None, None, :])
    residual = prediction_grid - y[None, None, :]
    loss_grid = np.mean(residual**2, axis=-1)
    return a_grid, b_grid, loss_grid


def plot_results(
    config: ExperimentConfig,
    x: torch.Tensor,
    y: torch.Tensor,
    true_a: float,
    true_b: float,
    init_a: float,
    init_b: float,
    trajectories: list[dict[str, np.ndarray]],
    batch_size: int,
) -> None:
    a_grid, b_grid, loss_grid = build_loss_surface(
        x.detach().cpu().numpy(),
        y.detach().cpu().numpy(),
        trajectories,
        true_a,
        true_b,
        config.grid_points,
    )

    fig, (ax_surface, ax_loss) = plt.subplots(
        1,
        2,
        figsize=(13, 5.5),
        gridspec_kw={"width_ratios": [1.2, 1]},
        constrained_layout=True,
    )

    contour_levels = np.geomspace(loss_grid.min() + 1e-4, loss_grid.max(), 18)
    contour = ax_surface.contour(
        a_grid,
        b_grid,
        loss_grid,
        levels=contour_levels,
        cmap="cividis",
        linewidths=1.0,
    )
    ax_surface.clabel(contour, inline=True, fontsize=8, fmt="%.2f")

    for result in trajectories:
        path = result["trajectory"]
        losses = result["losses"]
        ax_surface.plot(path[:, 0], path[:, 1], color=result["color"], lw=1.3, label=result["name"])
        ax_surface.scatter(path[0, 0], path[0, 1], color=result["color"], s=30, marker="o")
        ax_surface.scatter(path[-1, 0], path[-1, 1], color=result["color"], s=48, marker=">")
        ax_loss.plot(losses, color=result["color"], lw=1.3, label=result["name"])

    ax_surface.scatter(true_a, true_b, color="black", marker="*", s=180, label="True params")
    ax_surface.scatter(init_a, init_b, color="black", marker="x", s=90, linewidths=2, label="Init")
    ax_surface.set_title("Optimizer Trajectories In Parameter Space")
    ax_surface.set_xlabel("a")
    ax_surface.set_ylabel("b")
    ax_surface.legend(loc="upper right", fontsize=9)

    ax_loss.set_title("Full-Dataset Loss By Optimization Step")
    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("MSE loss")
    ax_loss.set_yscale("log")
    ax_loss.grid(alpha=0.25)

    equation = (
        "Target: y = tanh(a x) + 0.28 sin(b x) / (1 + 0.15 x^2) + noise"
        f" | true (a, b) = ({true_a:.2f}, {true_b:.2f}) | batch size = {batch_size}"
    )
    fig.suptitle(equation, fontsize=14)
    config.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.output, dpi=180)
    plt.close(fig)


def main() -> None:
    config = parse_args()
    torch.manual_seed(config.seed)

    x, y, true_a, true_b = make_dataset(config)
    batch_schedule = make_batch_schedule(config)
    init_a, init_b = 4, 1

    trajectories = [
        run_optimizer(spec, x, y, batch_schedule, config.steps, init_a=init_a, init_b=init_b)
        for spec in make_optimizer_specs(config.lr)
    ]
    plot_results(config, x, y, true_a, true_b, init_a, init_b, trajectories, config.batch_size)
    print(f"Saved plot to {config.output}")


if __name__ == "__main__":
    main()
