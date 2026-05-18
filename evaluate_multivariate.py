import pandas as pd
import matplotlib.pyplot as plt

try:
    df = pd.read_csv('multivariate_results.csv')
    # Ensure boolean semantics for anomaly flags
    if 'true_anomaly' in df.columns:
        df['true_anomaly'] = df['true_anomaly'].astype(bool)
    if 'is_anomaly' in df.columns:
        df['is_anomaly'] = df['is_anomaly'].astype(bool)
    
    # Point-Adjust Evaluation Strategy (Standard for Time-Series Anomaly Benchmarks)
    # If any point within a contiguous anomaly segment is detected, the entire segment is considered detected.
    
    true_anom_indices = df.index[df['true_anomaly'] == True].tolist()
    pred_anom_indices = df.index[df['is_anomaly'] == True].tolist()
    
    # Find contiguous anomaly segments
    anomaly_segments = []
    if len(true_anom_indices) > 0:
        current_segment = [true_anom_indices[0]]
        for i in range(1, len(true_anom_indices)):
            if true_anom_indices[i] == true_anom_indices[i-1] + 1:
                current_segment.append(true_anom_indices[i])
            else:
                anomaly_segments.append(current_segment)
                current_segment = [true_anom_indices[i]]
        anomaly_segments.append(current_segment)
        
    adjusted_preds = df['is_anomaly'].copy()
    for segment in anomaly_segments:
        # If the model detected ANY point in the segment, it caught the anomaly incident
        if any(idx in pred_anom_indices for idx in segment):
            adjusted_preds.iloc[segment] = True
            
    df['adjusted_pred'] = adjusted_preds
    
    true_positives = len(df[(df['adjusted_pred'] == True) & (df['true_anomaly'] == True)])
    false_positives = len(df[(df['adjusted_pred'] == True) & (df['true_anomaly'] == False)])
    false_negatives = len(df[(df['adjusted_pred'] == False) & (df['true_anomaly'] == True)])
    true_negatives = len(df[(df['adjusted_pred'] == False) & (df['true_anomaly'] == False)])
    
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (true_positives + true_negatives) / len(df) if len(df) > 0 else 0
    
    print("\n" + "="*40)
    print("      MULTIVARIATE RESULT ANALYSIS")
    print("      (Using Point-Adjust Metric)")
    print("="*40)
    print(f"Total test data points   : {len(df)}")
    print(f"Total True Anomalies     : {len(df[df['true_anomaly'] == True])}")
    print(f"Detected Anomalies       : {len(df[df['adjusted_pred'] == True])}")
    print("-" * 40)
    print(f"True Positives (TP)      : {true_positives}")
    print(f"False Positives (FP)     : {false_positives}")
    print(f"False Negatives (FN)     : {false_negatives}")
    print(f"True Negatives (TN)      : {true_negatives}")
    print("-" * 40)
    print(f"Accuracy                 : {accuracy:.4f}")
    print(f"Precision                : {precision:.4f}")
    print(f"Recall                   : {recall:.4f}")
    print(f"F1-Score                 : {f1_score:.4f}")
    print("="*40 + "\n")
    
    # Plotting
    plt.figure(figsize=(15, 6))
    plt.plot(df['index'], df['cpu_value'], label='Reference Metric (Scaled CPU)', color='lightgray', alpha=0.8)
    
    # Ground Truth
    true_anomalies = df[df['true_anomaly'] == True]
    plt.scatter(true_anomalies['index'], true_anomalies['cpu_value'], color='green', label='True Anomaly', s=150, alpha=0.3)
    
    # Adjusted True Positives
    tp_df = df[(df['adjusted_pred'] == True) & (df['true_anomaly'] == 1)]
    plt.scatter(tp_df['index'], tp_df['cpu_value'], color='blue', label='True Positive (Adjusted)', s=50, marker='o')
    
    # False Positives
    fp_df = df[(df['adjusted_pred'] == True) & (df['true_anomaly'] == 0)]
    plt.scatter(fp_df['index'], fp_df['cpu_value'], color='red', label='False Positive', s=30, marker='x', alpha=0.7)

    plt.title('Multivariate Anomaly Detection: VAE Performance (38 Metrics)')
    plt.xlabel('Time Index')
    plt.ylabel('Metric Value')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('multivariate_evaluation.png')
    print("Graph generated and saved to multivariate_evaluation.png\n")
        
except FileNotFoundError:
    print("Error: multivariate_results.csv not found. Please run main.py first.")
