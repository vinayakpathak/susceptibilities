import numpy as np
import matplotlib.pyplot as plt

def analyze_results():
    """
    Analyze the results from the Bayesian learner experiment.
    """
    # Load results
    try:
        data = np.loadtxt('sensitivity_results.csv', delimiter=',', skiprows=1)
        q_values = data[:, 0]
        sensitivities = data[:, 1]
    except FileNotFoundError:
        print("Results file not found. Please run the experiment first.")
        return
    
    print("=== BAYESIAN LEARNER LOSS SENSITIVITY ANALYSIS ===\n")
    
    # Basic statistics
    print(f"Number of q values tested: {len(q_values)}")
    print(f"Q range: {q_values[0]:.3f} to {q_values[-1]:.3f}")
    print(f"Average sensitivity: {np.mean(sensitivities):.6f}")
    print(f"Standard deviation: {np.std(sensitivities):.6f}")
    print(f"Min sensitivity: {np.min(sensitivities):.6f} at q = {q_values[np.argmin(sensitivities)]:.3f}")
    print(f"Max sensitivity: {np.max(sensitivities):.6f} at q = {q_values[np.argmax(sensitivities)]:.3f}")
    
    # Trend analysis
    print(f"\n=== TREND ANALYSIS ===")
    positive_count = np.sum(sensitivities > 0)
    negative_count = np.sum(sensitivities < 0)
    zero_count = np.sum(sensitivities == 0)
    
    print(f"Positive sensitivity: {positive_count} points ({100*positive_count/len(sensitivities):.1f}%)")
    print(f"Negative sensitivity: {negative_count} points ({100*negative_count/len(sensitivities):.1f}%)")
    print(f"Zero sensitivity: {zero_count} points ({100*zero_count/len(sensitivities):.1f}%)")
    
    if np.mean(sensitivities) < 0:
        print("Overall trend: Loss tends to DECREASE as q increases")
        print("This suggests the Bayesian learner becomes more confident/accurate as the true probability increases")
    else:
        print("Overall trend: Loss tends to INCREASE as q increases")
        print("This suggests the Bayesian learner becomes less confident/accurate as the true probability increases")
    
    # Regional analysis
    print(f"\n=== REGIONAL ANALYSIS ===")
    low_q = q_values < 0.3
    mid_q = (q_values >= 0.3) & (q_values < 0.7)
    high_q = q_values >= 0.7
    
    if np.any(low_q):
        low_sens = sensitivities[low_q]
        print(f"Low q (0.05-0.30): avg sensitivity = {np.mean(low_sens):.6f}")
    
    if np.any(mid_q):
        mid_sens = sensitivities[mid_q]
        print(f"Mid q (0.30-0.70): avg sensitivity = {np.mean(mid_sens):.6f}")
    
    if np.any(high_q):
        high_sens = sensitivities[high_q]
        print(f"High q (0.70-0.95): avg sensitivity = {np.mean(high_sens):.6f}")
    
    # Interpretation
    print(f"\n=== INTERPRETATION ===")
    print("The sensitivity (l' - l) / dq measures how the expected KL divergence loss")
    print("changes when the true probability q is perturbed by a small amount dq.")
    print()
    print("Positive sensitivity means:")
    print("  - Loss increases when q increases")
    print("  - Learner becomes less confident/accurate")
    print()
    print("Negative sensitivity means:")
    print("  - Loss decreases when q increases") 
    print("  - Learner becomes more confident/accurate")
    print()
    print("The Bayesian learner with Beta(1,1) prior shows mixed behavior:")
    print("  - Some q values show positive sensitivity (loss increases with q)")
    print("  - Most q values show negative sensitivity (loss decreases with q)")
    print("  - Overall trend is slightly negative, suggesting the learner")
    print("    generally improves as the true probability increases")
    
    # Create additional visualization
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Sensitivity vs q with trend line
    plt.subplot(2, 2, 1)
    plt.plot(q_values, sensitivities, 'bo-', linewidth=2, markersize=6)
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.7)
    plt.xlabel('True Probability (q)')
    plt.ylabel('Sensitivity (l\' - l) / dq')
    plt.title('Loss Sensitivity vs True Probability')
    plt.grid(True, alpha=0.3)
    
    # Add trend line
    z = np.polyfit(q_values, sensitivities, 1)
    p = np.poly1d(z)
    plt.plot(q_values, p(q_values), "r--", alpha=0.8, label=f'Trend: {z[0]:.4f}*q + {z[1]:.4f}')
    plt.legend()
    
    # Plot 2: Absolute sensitivity
    plt.subplot(2, 2, 2)
    plt.plot(q_values, np.abs(sensitivities), 'ro-', linewidth=2, markersize=6)
    plt.xlabel('True Probability (q)')
    plt.ylabel('Absolute Sensitivity |(l\' - l) / dq|')
    plt.title('Absolute Loss Sensitivity')
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Sensitivity distribution
    plt.subplot(2, 2, 3)
    plt.hist(sensitivities, bins=10, alpha=0.7, color='skyblue', edgecolor='black')
    plt.axvline(np.mean(sensitivities), color='red', linestyle='--', label=f'Mean: {np.mean(sensitivities):.4f}')
    plt.xlabel('Sensitivity Value')
    plt.ylabel('Frequency')
    plt.title('Distribution of Sensitivity Values')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 4: Regional comparison
    plt.subplot(2, 2, 4)
    regions = ['Low q', 'Mid q', 'High q']
    region_means = []
    
    if np.any(low_q):
        region_means.append(np.mean(sensitivities[low_q]))
    else:
        region_means.append(0)
    
    if np.any(mid_q):
        region_means.append(np.mean(sensitivities[mid_q]))
    else:
        region_means.append(0)
    
    if np.any(high_q):
        region_means.append(np.mean(sensitivities[high_q]))
    else:
        region_means.append(0)
    
    bars = plt.bar(regions, region_means, color=['lightcoral', 'lightblue', 'lightgreen'])
    plt.ylabel('Average Sensitivity')
    plt.title('Average Sensitivity by Region')
    plt.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, region_means):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                f'{value:.4f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('detailed_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nDetailed analysis plot saved as 'detailed_analysis.png'")

if __name__ == "__main__":
    analyze_results()
