import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import beta
from scipy.special import kl_div

def kl_divergence_bernoulli(q, p):
    """
    Calculate KL divergence KL(q || p) for Bernoulli distributions.
    
    Args:
        q: true probability (ground truth)
        p: predicted probability
        
    Returns:
        KL divergence value
    """
    # Handle edge cases to avoid log(0)
    if q == 0:
        if p == 0:
            return 0.0
        else:
            return 0.0  # KL(0 || p) = 0 for any p when q=0
    elif q == 1:
        if p == 1:
            return 0.0
        else:
            return np.inf  # KL(1 || p) = inf for p < 1
    
    if p == 0 or p == 1:
        return np.inf  # KL divergence is infinite when p is 0 or 1
    
    # KL(q || p) = q * log(q/p) + (1-q) * log((1-q)/(1-p))
    return q * np.log(q / p) + (1 - q) * np.log((1 - q) / (1 - p))

def expected_kl_loss(q, s, f):
    """
    Calculate the expected KL divergence loss over the posterior Beta(s+1, f+1).
    
    Args:
        q: true probability
        s: number of successes (1's)
        f: number of failures (0's)
        
    Returns:
        Expected KL divergence loss
    """
    # Posterior is Beta(s+1, f+1)
    alpha = s + 1
    beta_param = f + 1
    
    # For numerical integration, we'll sample from the posterior
    # and compute the expected loss
    n_samples = 10000
    p_samples = np.random.beta(alpha, beta_param, n_samples)
    
    # Calculate KL divergence for each sample
    kl_values = np.array([kl_divergence_bernoulli(q, p) for p in p_samples])
    
    # Return the mean (expected value)
    return np.mean(kl_values)

def run_experiment(q, n, m):
    """
    Run the experiment for a given true probability q.
    
    Args:
        q: true probability
        n: number of samples to generate each time
        m: number of times to repeat the experiment
        
    Returns:
        Average expected KL divergence loss
    """
    losses = []
    
    for _ in range(m):
        # Generate n iid samples from Bernoulli(q)
        samples = np.random.binomial(1, q, n)
        
        # Count successes and failures
        s = np.sum(samples)  # number of 1's
        f = n - s            # number of 0's
        
        # Calculate expected KL loss for this set of samples
        loss = expected_kl_loss(q, s, f)
        losses.append(loss)
    
    # Return average loss
    return np.mean(losses)

def sensitivity_analysis(q_values, n, m, dq=0.01):
    """
    Analyze the sensitivity of the loss to changes in q.
    
    Args:
        q_values: array of q values to test
        n: number of samples
        m: number of experiments
        dq: small increment for q
        
    Returns:
        q_values: array of q values
        sensitivities: array of (l' - l) / dq values
    """
    sensitivities = []
    
    for q in q_values:
        # Calculate loss at q
        l = run_experiment(q, n, m)
        
        # Calculate loss at q + dq
        l_prime = run_experiment(q + dq, n, m)
        
        # Calculate sensitivity
        sensitivity = (l_prime - l) / dq
        sensitivities.append(sensitivity)
        
        print(f"q = {q:.3f}: l = {l:.6f}, l' = {l_prime:.6f}, sensitivity = {sensitivity:.6f}")
    
    return q_values, np.array(sensitivities)

def plot_results(q_values, sensitivities, n, m):
    """
    Plot the sensitivity results.
    
    Args:
        q_values: array of q values
        sensitivities: array of sensitivity values
        n: number of samples used
        m: number of experiments
    """
    plt.figure(figsize=(12, 8))
    
    # Set style
    plt.style.use('default')
    
    # Plot sensitivity
    plt.subplot(2, 1, 1)
    plt.plot(q_values, sensitivities, 'b-o', linewidth=2, markersize=6)
    plt.xlabel('True Probability (q)')
    plt.ylabel('Sensitivity (l\' - l) / dq')
    plt.title(f'Loss Sensitivity to Changes in q\n(n={n}, m={m})')
    plt.grid(True, alpha=0.3)
    
    # Add horizontal line at y=0 for reference
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.7)
    
    # Plot absolute sensitivity
    plt.subplot(2, 1, 2)
    plt.plot(q_values, np.abs(sensitivities), 'r-o', linewidth=2, markersize=6)
    plt.xlabel('True Probability (q)')
    plt.ylabel('Absolute Sensitivity |(l\' - l) / dq|')
    plt.title('Absolute Loss Sensitivity')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('sensitivity_plot.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Plot saved as 'sensitivity_plot.png'")

def main():
    """
    Main function to run the experiment.
    """
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Parameters
    n = 400  # number of samples (increased from 100)
    m = 200  # number of experiments (increased from 50)
    dq = 0.01  # small increment for q
    
    # Range of q values to test (avoiding 0 and 1 for numerical stability)
    q_values = np.linspace(0.05, 0.95, 19)  # Back to 19 values
    
    print(f"Running experiment with n={n}, m={m}, dq={dq}")
    print(f"Testing q values from {q_values[0]:.3f} to {q_values[-1]:.3f}")
    print("-" * 60)
    
    # Run sensitivity analysis
    q_values, sensitivities = sensitivity_analysis(q_values, n, m, dq)
    
    print("-" * 60)
    print(f"Experiment completed!")
    print(f"Average sensitivity: {np.mean(sensitivities):.6f}")
    print(f"Std sensitivity: {np.std(sensitivities):.6f}")
    print(f"Min sensitivity: {np.min(sensitivities):.6f}")
    print(f"Max sensitivity: {np.max(sensitivities):.6f}")
    
    # Find q values with positive and negative sensitivity
    positive_mask = sensitivities > 0
    negative_mask = sensitivities < 0
    
    if np.any(positive_mask):
        print(f"Positive sensitivity at q values: {q_values[positive_mask]}")
    if np.any(negative_mask):
        print(f"Negative sensitivity at q values: {q_values[negative_mask]}")
    
    # Check if sensitivity is mostly negative (indicating loss decreases with q)
    if np.mean(sensitivities) < 0:
        print("Overall trend: Loss tends to decrease as q increases")
    else:
        print("Overall trend: Loss tends to increase as q increases")
    
    # Plot results
    plot_results(q_values, sensitivities, n, m)
    
    # Save results
    results = np.column_stack((q_values, sensitivities))
    np.savetxt('sensitivity_results.csv', results, 
               delimiter=',', header='q,sensitivity', comments='')
    print("Results saved to 'sensitivity_results.csv'")

if __name__ == "__main__":
    main()
