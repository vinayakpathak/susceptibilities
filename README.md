# Bayesian Learner Loss Sensitivity Experiment

This project implements an experiment to analyze how a Bayesian learner's loss changes when the true probability of a Bernoulli random variable is perturbed.

## Problem Description

We have a Bernoulli random variable that takes values 0 or 1 with probability q. A "learner" algorithm:

1. Sees n iid samples from this distribution
2. Outputs a probability p ∈ [0,1] as its guess
3. Incurs loss defined as KL divergence KL(q || p)

The learner uses a Bayesian approach:
- **Prior**: Beta(1,1) (uniform prior)
- **Posterior**: Beta(s+1, f+1) where s = # of 1's, f = # of 0's
- **Loss**: Expected KL divergence over the posterior distribution

## Experiment Parameters

- **n**: Number of samples generated each time
- **m**: Number of times to repeat the experiment
- **dq**: Small increment to perturb q
- **q**: True probability values to test

## What We Measure

For each q value, we:
1. Generate n samples m times
2. For each set of samples, compute the expected KL loss
3. Average the m loss values to get l
4. Repeat with q + dq to get l'
5. Calculate sensitivity: (l' - l) / dq

## Files

- `experiment.py`: Main experiment script
- `requirements.txt`: Python dependencies
- `README.md`: This documentation

## Running the Experiment

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the experiment:
   ```bash
   python experiment.py
   ```

## Output

The script will:
- Print progress and results to console
- Display interactive plots showing sensitivity vs q
- Save results to `sensitivity_results.csv`

## Key Functions

- `kl_divergence_bernoulli(q, p)`: Computes KL divergence for Bernoulli distributions
- `expected_kl_loss(q, s, f)`: Computes expected loss over Beta posterior
- `run_experiment(q, n, m)`: Runs the experiment for a given q
- `sensitivity_analysis()`: Computes sensitivity across q values
- `plot_results()`: Visualizes the results

## Mathematical Details

The KL divergence for Bernoulli distributions is:
```
KL(q || p) = q * log(q/p) + (1-q) * log((1-q)/(1-p))
```

The posterior distribution after seeing s successes and f failures is:
```
Beta(s+1, f+1)
```

The expected loss is computed by sampling from this posterior and averaging the KL divergence values.
