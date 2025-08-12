import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.signal import savgol_filter

def analyze_patterns():
    """
    Analyze patterns in the sensitivity data and identify trends.
    """
    # Load results
    try:
        data = np.loadtxt('sensitivity_results.csv', delimiter=',', skiprows=1)
        q_values = data[:, 0]
        sensitivities = data[:, 1]
    except FileNotFoundError:
        print("Results file not found. Please run the experiment first.")
        return
    
    print("=== PATTERN ANALYSIS ===\n")
    
    # 1. Smooth the data to identify trends
    if len(sensitivities) > 5:
        # Apply Savitzky-Golay filter for smoothing
        window_length = min(7, len(sensitivities) // 2 * 2 + 1)  # Must be odd
        if window_length >= 3:
            smoothed = savgol_filter(sensitivities, window_length, 2)
        else:
            smoothed = sensitivities
    else:
        smoothed = sensitivities
    
    # 2. Find local extrema
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(sensitivities)
    valleys, _ = find_peaks(-sensitivities)
    
    print(f"Local maxima (peaks) at q values: {q_values[peaks]}")
    print(f"Local minima (valleys) at q values: {q_values[valleys]}")
    
    # 3. Analyze oscillations
    if len(peaks) > 1 and len(valleys) > 1:
        # Calculate average distance between peaks/valleys
        peak_distances = np.diff(q_values[peaks])
        valley_distances = np.diff(q_values[valleys])
        
        print(f"\nAverage distance between peaks: {np.mean(peak_distances):.3f}")
        print(f"Average distance between valleys: {np.mean(valley_distances):.3f}")
    
    # 4. Check for periodicity
    if len(sensitivities) > 10:
        # Simple autocorrelation analysis
        autocorr = np.correlate(sensitivities, sensitivities, mode='full')
        autocorr = autocorr[len(sensitivities)-1:]
        
        # Find first peak after lag 0
        if len(autocorr) > 5:
            # Look for first significant peak
            threshold = 0.5 * np.max(autocorr[1:])
            significant_peaks = np.where(autocorr[1:] > threshold)[0] + 1
            if len(significant_peaks) > 0:
                first_peak = significant_peaks[0]
                print(f"\nPotential periodicity: {first_peak} steps")
    
    # 5. Analyze sensitivity magnitude patterns
    abs_sensitivities = np.abs(sensitivities)
    print(f"\nSensitivity magnitude analysis:")
    print(f"  Mean magnitude: {np.mean(abs_sensitivities):.6f}")
    print(f"  Std magnitude: {np.std(abs_sensitivities):.6f}")
    print(f"  Max magnitude: {np.max(abs_sensitivities):.6f}")
    
    # 6. Check for symmetry around q = 0.5
    if len(q_values) % 2 == 1:  # Odd number of points
        mid_idx = len(q_values) // 2
        left_half = sensitivities[:mid_idx]
        right_half = sensitivities[mid_idx+1:][::-1]  # Reverse to compare
        
        if len(left_half) == len(right_half):
            correlation = np.corrcoef(left_half, right_half)[0, 1]
            print(f"\nSymmetry around q = 0.5: correlation = {correlation:.4f}")
            if correlation > 0.7:
                print("  Strong symmetry detected!")
            elif correlation > 0.4:
                print("  Moderate symmetry detected.")
            else:
                print("  Weak or no symmetry detected.")
    
    # 7. Create enhanced visualization
    plt.figure(figsize=(16, 12))
    
    # Plot 1: Original data with smoothing
    plt.subplot(2, 3, 1)
    plt.plot(q_values, sensitivities, 'bo-', linewidth=1, markersize=4, alpha=0.7, label='Original')
    if len(smoothed) == len(sensitivities):
        plt.plot(q_values, smoothed, 'r-', linewidth=2, label='Smoothed')
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    plt.xlabel('True Probability (q)')
    plt.ylabel('Sensitivity')
    plt.title('Sensitivity with Smoothing')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Highlight peaks and valleys
    plt.subplot(2, 3, 2)
    plt.plot(q_values, sensitivities, 'b-', linewidth=1)
    plt.plot(q_values[peaks], sensitivities[peaks], 'ro', markersize=8, label='Peaks')
    plt.plot(q_values[valleys], sensitivities[valleys], 'go', markersize=8, label='Valleys')
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    plt.xlabel('True Probability (q)')
    plt.ylabel('Sensitivity')
    plt.title('Local Extrema')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Sensitivity magnitude
    plt.subplot(2, 3, 3)
    plt.plot(q_values, abs_sensitivities, 'purple', linewidth=2)
    plt.xlabel('True Probability (q)')
    plt.ylabel('|Sensitivity|')
    plt.title('Sensitivity Magnitude')
    plt.grid(True, alpha=0.3)
    
    # Plot 4: Histogram with normal fit
    plt.subplot(2, 3, 4)
    plt.hist(sensitivities, bins=15, alpha=0.7, color='skyblue', edgecolor='black', density=True)
    
    # Fit normal distribution
    mu, sigma = stats.norm.fit(sensitivities)
    x = np.linspace(min(sensitivities), max(sensitivities), 100)
    y = stats.norm.pdf(x, mu, sigma)
    plt.plot(x, y, 'r-', linewidth=2, label=f'Normal(μ={mu:.4f}, σ={sigma:.4f})')
    
    plt.xlabel('Sensitivity Value')
    plt.ylabel('Density')
    plt.title('Sensitivity Distribution with Normal Fit')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 5: Cumulative sensitivity
    plt.subplot(2, 3, 5)
    cumulative = np.cumsum(sensitivities)
    plt.plot(q_values, cumulative, 'b-', linewidth=2)
    plt.xlabel('True Probability (q)')
    plt.ylabel('Cumulative Sensitivity')
    plt.title('Cumulative Sensitivity')
    plt.grid(True, alpha=0.3)
    
    # Plot 6: Sensitivity vs q with trend analysis
    plt.subplot(2, 3, 6)
    plt.plot(q_values, sensitivities, 'bo-', linewidth=1, markersize=4)
    
    # Fit polynomial trends
    for degree in [1, 2, 3]:
        if len(q_values) > degree + 1:
            coeffs = np.polyfit(q_values, sensitivities, degree)
            poly = np.poly1d(coeffs)
            plt.plot(q_values, poly(q_values), '--', alpha=0.7, 
                    label=f'Degree {degree}')
    
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    plt.xlabel('True Probability (q)')
    plt.ylabel('Sensitivity')
    plt.title('Sensitivity with Polynomial Fits')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('pattern_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nPattern analysis plot saved as 'pattern_analysis.png'")
    
    # 8. Summary statistics
    print(f"\n=== SUMMARY STATISTICS ===")
    print(f"Total q values: {len(q_values)}")
    print(f"Range: {q_values[0]:.3f} to {q_values[-1]:.3f}")
    print(f"Step size: {q_values[1] - q_values[0]:.3f}")
    print(f"Mean sensitivity: {np.mean(sensitivities):.6f}")
    print(f"Median sensitivity: {np.median(sensitivities):.6f}")
    print(f"Skewness: {stats.skew(sensitivities):.4f}")
    print(f"Kurtosis: {stats.kurtosis(sensitivities):.4f}")
    
    # 9. Identify interesting regions
    print(f"\n=== INTERESTING REGIONS ===")
    
    # High sensitivity regions
    high_sens_threshold = np.percentile(abs_sensitivities, 75)
    high_sens_mask = abs_sensitivities > high_sens_threshold
    if np.any(high_sens_mask):
        print(f"High sensitivity regions (|sensitivity| > {high_sens_threshold:.4f}):")
        for i in np.where(high_sens_mask)[0]:
            print(f"  q = {q_values[i]:.3f}: sensitivity = {sensitivities[i]:.6f}")
    
    # Low sensitivity regions
    low_sens_threshold = np.percentile(abs_sensitivities, 25)
    low_sens_mask = abs_sensitivities < low_sens_threshold
    if np.any(low_sens_mask):
        print(f"\nLow sensitivity regions (|sensitivity| < {low_sens_threshold:.4f}):")
        for i in np.where(low_sens_mask)[0]:
            print(f"  q = {q_values[i]:.3f}: sensitivity = {sensitivities[i]:.6f}")

if __name__ == "__main__":
    analyze_patterns()
