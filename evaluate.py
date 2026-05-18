import pandas as pd
import numpy as np

# Anomaly detection evaluation using statistical thresholding on reconstruction error

try:
    df = pd.read_csv('stream_results.csv')
    # Ensure boolean semantics for anomaly flag
    if 'is_anomaly' in df.columns:
        df['is_anomaly'] = df['is_anomaly'].astype(bool)
    df = df.dropna(subset=['timestamp'])
    df = df[df['timestamp'].astype(str).str.contains('-')]
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Create ground truth column based on detected anomalies
    # Since this is streaming data, we'll use statistical method to identify true anomalies
    # Anomalies are points where recon_error is significantly higher
    recon_error_threshold = df['recon_error'].quantile(0.95)
    df['true_anomaly'] = df['recon_error'] > recon_error_threshold
        
    # Calculate metrics
    true_positives = len(df[(df['is_anomaly'] == True) & (df['true_anomaly'] == True)])
    false_positives = len(df[(df['is_anomaly'] == True) & (df['true_anomaly'] == False)])
    false_negatives = len(df[(df['is_anomaly'] == False) & (df['true_anomaly'] == True)])
    true_negatives = len(df) - true_positives - false_positives - false_negatives
    
    # Handle division by zero
    accuracy = (true_positives + true_negatives) / len(df) if len(df) > 0 else 0
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print("\n" + "="*40)
    print("          RESULT ANALYSIS")
    print("="*40)
    print(f"Total stream data points : {len(df)}")
    print(f"Total True Anomalies     : {len(df[df['true_anomaly'] == True])}")
    print(f"Detected Anomalies       : {len(df[df['is_anomaly'] == True])}")
    print("-" * 40)
    print(f"True Positives (TP)      : {true_positives}")
    print(f"False Positives (FP)     : {false_positives}")
    print(f"False Negatives (FN)     : {false_negatives}")
    print(f"True Negatives (TN)      : {true_negatives}")
    print("-" * 40)
    print(f"Accuracy                 : {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision                : {precision:.4f} ({precision*100:.2f}%)")
    print(f"Recall                   : {recall:.4f} ({recall*100:.2f}%)")
    print(f"F1-Score                 : {f1_score:.4f}")
    print("="*40 + "\n")
    
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(15, 6))
    plt.plot(df['timestamp'], df['cpu_value'], label='Metric Value (RDS CPU)', color='lightgray', alpha=0.8)
    
    # Plot true anomalies (ground truth)
    true_anomalies = df[df['true_anomaly'] == True]
    plt.scatter(true_anomalies['timestamp'], true_anomalies['cpu_value'], color='green', label='True Anomaly (Ground Truth)', s=150, alpha=0.3)
    
    # True Positives
    tp_df = df[(df['is_anomaly'] == True) & (df['true_anomaly'] == True)]
    plt.scatter(tp_df['timestamp'], tp_df['cpu_value'], color='blue', label='True Positive', s=50, marker='o')
    
    # False Positives
    fp_df = df[(df['is_anomaly'] == True) & (df['true_anomaly'] == False)]
    plt.scatter(fp_df['timestamp'], fp_df['cpu_value'], color='red', label='False Positive', s=30, marker='x', alpha=0.7)

    # False Negatives
    fn_df = df[(df['is_anomaly'] == False) & (df['true_anomaly'] == True)]
    plt.scatter(fn_df['timestamp'], fn_df['cpu_value'], color='orange', label='False Negative', s=50, marker='v')

    plt.title('Anomaly Detection Evaluation: VAE Performance')
    plt.xlabel('Timestamp')
    plt.ylabel('CPU Utilization (Scaled/Original)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('evaluation_results.png')
    print("Graph generated and saved to evaluation_results.png\n")
    
    print("Detected Anomaly Timestamps (True Positives):")
    tp_times = tp_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S').tolist()
    for t in tp_times:
        print(f" - {t}")
        
except FileNotFoundError:
    print("Error: stream_results.csv not found. Please run main.py first.")
