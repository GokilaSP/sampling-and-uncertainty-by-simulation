"""Core functions for sampling and uncertainty simulation."""

import numpy as np


def create_population(size=100_000, seed=42):
    """Create a positively skewed population and return it with its true mean."""
    rng = np.random.default_rng(seed)
    population = rng.exponential(scale=50.0, size=size)
    return population, float(np.mean(population))


def run_sampling_simulation(population, sample_size, repetitions=2_000, seed=123):
    """Draw repeated samples and return their means and uncertainty summaries."""
    if sample_size <= 1:
        raise ValueError("sample_size must be greater than 1")
    if sample_size > len(population):
        raise ValueError("sample_size cannot exceed the population size")
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1")

    rng = np.random.default_rng(seed)
    means = np.empty(repetitions, dtype=float)
    for i in range(repetitions):
        sample = rng.choice(population, size=sample_size, replace=False)
        means[i] = np.mean(sample)

    return {
        "sample_means": means,
        "average_estimate": float(np.mean(means)),
        "simulation_standard_error": float(np.std(means, ddof=1)),
        "mean_estimated_standard_error": float(
            np.mean([np.std(rng.choice(population, size=sample_size, replace=False), ddof=1)
                     / np.sqrt(sample_size) for _ in range(200)])
        ),
        "lower_95": float(np.percentile(means, 2.5)),
        "upper_95": float(np.percentile(means, 97.5)),
    }


def bootstrap_mean(sample, repetitions=5_000, seed=456):
    """Estimate the sampling distribution of the mean by bootstrap resampling."""
    sample = np.asarray(sample, dtype=float)
    if sample.size < 2:
        raise ValueError("sample must contain at least two observations")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, sample.size, size=(repetitions, sample.size))
    bootstrap_means = np.mean(sample[indices], axis=1)
    return {
        "bootstrap_means": bootstrap_means,
        "estimate": float(np.mean(sample)),
        "standard_error": float(np.std(bootstrap_means, ddof=1)),
        "lower_95": float(np.percentile(bootstrap_means, 2.5)),
        "upper_95": float(np.percentile(bootstrap_means, 97.5)),
    }
