import pandas as pd
import numpy as np

# Ground truth anomaly windows (same as evaluate.py)
ANOMALY_WINDOWS = [
    ("2014-02-25 07:00:00", "2014-02-25 08:00:00"),
    ("2014-02-27 05:00:00", "2014-02-27 06:00:00")
]

def compute_metrics(df, pred_col='is_anomaly'):
    tp = len(df[(df[pred_col] == True) & (df['true_anomaly'] == True)])
    fp = len(df[(df[pred_col] == True) & (df['true_anomaly'] == False)])
    fn = len(df[(df[pred_col] == False) & (df['true_anomaly'] == True)])
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision, 'recall': recall, 'f1': f1}

def main():
    df = pd.read_csv('stream_results.csv')
    df = df.dropna(subset=['timestamp'])
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # ground truth
    df['true_anomaly'] = False
    for start, end in ANOMALY_WINDOWS:
        start_dt = pd.to_datetime(start)
        end_dt = pd.to_datetime(end)
        df.loc[(df['timestamp'] >= start_dt) & (df['timestamp'] <= end_dt), 'true_anomaly'] = True

    # ensure recon_error and threshold exist
    if 'recon_error' not in df.columns or 'threshold' not in df.columns:
        print('stream_results.csv missing recon_error or threshold columns')
        return

    factors = np.linspace(0.1, 3.0, 60)
    results = []
    for f in factors:
        df['pred'] = df['recon_error'] > (df['threshold'] * f)
        metrics = compute_metrics(df, pred_col='pred')
        metrics.update({'factor': f})
        results.append(metrics)

    res_df = pd.DataFrame(results)

    # best by precision
    best_prec = res_df.loc[res_df['precision'].idxmax()]
    # best by f1
    best_f1 = res_df.loc[res_df['f1'].idxmax()]

    print('\nBest by Precision:')
    print(f" factor={best_prec['factor']:.3f}  precision={best_prec['precision']:.4f}  recall={best_prec['recall']:.4f}  f1={best_prec['f1']:.4f}  TP/FP/FN={int(best_prec['tp'])}/{int(best_prec['fp'])}/{int(best_prec['fn'])}")

    print('\nBest by F1:')
    print(f" factor={best_f1['factor']:.3f}  precision={best_f1['precision']:.4f}  recall={best_f1['recall']:.4f}  f1={best_f1['f1']:.4f}  TP/FP/FN={int(best_f1['tp'])}/{int(best_f1['fp'])}/{int(best_f1['fn'])}")

    # save results
    res_df.to_csv('threshold_sweep_results.csv', index=False)
    print('\nSaved sweep results to threshold_sweep_results.csv')

if __name__ == '__main__':
    main()
