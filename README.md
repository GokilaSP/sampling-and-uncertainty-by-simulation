# Sampling and Uncertainty by Simulation

A beginner-friendly Python project that uses Monte Carlo simulation to explore how sample size affects uncertainty in estimates.

## Project objectives
- Generate repeated random samples from a population.
- Study the sampling distribution of the sample mean.
- Estimate uncertainty using standard error and 95% confidence intervals.
- Use bootstrap resampling to estimate uncertainty without assuming a normal population.
- Compare results for different sample sizes and save charts and CSV files.

## Requirements
- Python 3.9+
- NumPy
- Pandas
- Matplotlib
- SciPy

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the project

From the project folder:

```bash
python main.py
```

The program runs simulations for sample sizes 10, 30, 50, 100, and 500. It saves:
- `outputs/simulation_results.csv`
- `outputs/sampling_distribution.png`
- `outputs/uncertainty_vs_sample_size.png`
- `outputs/bootstrap_distribution.png`

## What the simulation does
1. Creates a right-skewed population using an exponential distribution.
2. Draws many random samples at each selected sample size.
3. Calculates the sample mean for every repetition.
4. Measures the spread of the simulated sample means.
5. Calculates confidence intervals and compares them with the known population mean.
6. Applies bootstrap resampling to one sample to estimate the uncertainty in its mean.

## Main concepts
- **Sampling:** Selecting a subset of observations from a population.
- **Sampling distribution:** The distribution of a statistic (here, the sample mean) across repeated samples.
- **Standard error:** The standard deviation of the sampling distribution.
- **Confidence interval:** A range produced by a method that has a stated long-run coverage level.
- **Monte Carlo simulation:** Repeating random experiments to study variability.
- **Bootstrap:** Repeatedly resampling observations from an available sample, with replacement.

## Project structure

```text
.
├── main.py
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   └── simulation.py
├── tests/
│   └── test_simulation.py
└── outputs/
```

## Customization
Change `SAMPLE_SIZES`, `N_SIMULATIONS`, or `POPULATION_SIZE` in `main.py` to explore other settings.
