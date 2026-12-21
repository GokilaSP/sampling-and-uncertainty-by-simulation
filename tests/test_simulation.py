import numpy as np
import pytest
from src.simulation import create_population, run_sampling_simulation, bootstrap_mean


def test_population_is_created():
    population, true_mean = create_population(size=1000, seed=1)
    assert len(population) == 1000
    assert true_mean > 0


def test_sampling_simulation_returns_expected_number_of_means():
    population, _ = create_population(size=2000, seed=2)
    result = run_sampling_simulation(population, sample_size=20, repetitions=100, seed=3)
    assert len(result["sample_means"]) == 100
    assert result["simulation_standard_error"] > 0


def test_bootstrap_mean_returns_interval():
    result = bootstrap_mean(np.array([2, 3, 4, 5, 6]), repetitions=500, seed=4)
    assert result["lower_95"] <= result["upper_95"]


def test_invalid_sample_size_raises_error():
    population, _ = create_population(size=100, seed=5)
    with pytest.raises(ValueError):
        run_sampling_simulation(population, sample_size=1)
