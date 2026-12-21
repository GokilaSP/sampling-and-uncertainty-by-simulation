"""Run the Sampling and Uncertainty by Simulation project."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.simulation import create_population, run_sampling_simulation, bootstrap_mean

OUTPUT_DIR = Path("outputs")
SAMPLE_SIZES = [10, 30, 50, 100, 500]
N_SIMULATIONS = 2_000
POPULATION_SIZE = 100_000


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    population, true_mean = create_population(POPULATION_SIZE)
    results = []
    all_means = {}

    for n in SAMPLE_SIZES:
        result = run_sampling_simulation(
            population, sample_size=n, repetitions=N_SIMULATIONS, seed=100 + n
        )
        all_means[n] = result["sample_means"]
        results.append({
            "sample_size": n,
            "true_population_mean": true_mean,
            "average_sample_mean": result["average_estimate"],
            "simulation_standard_error": result["simulation_standard_error"],
            "mean_estimated_standard_error": result["mean_estimated_standard_error"],
            "sampling_distribution_2.5_percentile": result["lower_95"],
            "sampling_distribution_97.5_percentile": result["upper_95"],
        })

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_DIR / "simulation_results.csv", index=False)

    # Plot the sampling distribution for each sample size.
    fig, axes = plt.subplots(len(SAMPLE_SIZES), 1, figsize=(9, 11), sharex=True)
    for ax, n in zip(axes, SAMPLE_SIZES):
        ax.hist(all_means[n], bins=35, density=True, alpha=0.8)
        ax.axvline(true_mean, linestyle="--", linewidth=2, label="True population mean")
        ax.set_ylabel(f"n={n}")
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("Sample mean")
    fig.suptitle("Sampling distributions for different sample sizes")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "sampling_distribution.png", dpi=160)
    plt.close(fig)

    # Compare uncertainty with sample size.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["sample_size"], df["simulation_standard_error"], marker="o",
            label="Simulated standard error")
    ax.plot(df["sample_size"], df["mean_estimated_standard_error"], marker="s",
            label="Average estimated standard error")
    ax.set_xlabel("Sample size")
    ax.set_ylabel("Standard error")
    ax.set_title("Uncertainty generally decreases as sample size increases")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "uncertainty_vs_sample_size.png", dpi=160)
    plt.close(fig)

    # Bootstrap demonstration using one random sample.
    rng = np.random.default_rng(2026)
    observed_sample = rng.choice(population, size=50, replace=False)
    boot = bootstrap_mean(observed_sample)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(boot["bootstrap_means"], bins=40, density=True, alpha=0.8)
    ax.axvline(boot["estimate"], linestyle="--", linewidth=2,
               label="Observed sample mean")
    ax.set_xlabel("Bootstrap sample mean")
    ax.set_ylabel("Density")
    ax.set_title("Bootstrap distribution of the sample mean (n=50)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "bootstrap_distribution.png", dpi=160)
    plt.close(fig)

    print(f"True population mean: {true_mean:.3f}")
    print("\nSimulation summary:")
    print(df.to_string(index=False))
    print("\nBootstrap summary:")
    print(f"Estimate: {boot['estimate']:.3f}")
    print(f"Bootstrap standard error: {boot['standard_error']:.3f}")
    print(f"95% percentile interval: [{boot['lower_95']:.3f}, {boot['upper_95']:.3f}]")
    print(f"\nFiles saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
