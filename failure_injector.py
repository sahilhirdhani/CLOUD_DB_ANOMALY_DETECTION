import argparse
import random
import time
import pandas as pd
from pathlib import Path
import logging

logger = logging.getLogger('injector')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | [INJECTOR] | %(levelname)-7s | %(message)s',
    datefmt='%H:%M:%S'
)

# Simple failure injector: append synthetic anomaly rows to stream_results.csv
# Rows reference indices from multivariate_results.csv so workers can compute probabilities


def main(num_inject: int = 10, severity: float = 5.0, out_file: str = 'stream_results.csv'):
    base = Path('.')
    multi_file = base / 'multivariate_results.csv'
    out_file = base / out_file

    if not multi_file.exists():
        logger.error('✗ multivariate_results.csv not found')
        return

    df_multi = pd.read_csv(multi_file)
    indices = df_multi['index'].tolist() if 'index' in df_multi.columns else df_multi.index.tolist()

    inject_rows = []
    now = pd.Timestamp.now()
    for i in range(num_inject):
        idx = random.choice(indices)
        # find threshold and base cpu value
        row = df_multi[df_multi['index'] == idx].iloc[0] if 'index' in df_multi.columns else df_multi.iloc[idx]
        base_thresh = float(row['threshold']) if 'threshold' in row.index else 1.0
        base_cpu = float(row['cpu_value']) if 'cpu_value' in row.index else (float(row.get('value', 0.0)) if 'value' in row.index else 0.0)
        injected_recon = base_thresh * severity
        inject_rows.append({
            'timestamp': (now + pd.Timedelta(seconds=i)).strftime('%Y-%m-%d %H:%M:%S.%f'),
            'worker': 'injected',
            'index': int(idx),
            'cpu_value': base_cpu,
            'is_anomaly': True,
            'recon_error': injected_recon,
            'latency': 0.001,
        })

    # append to existing stream file or create new
    if out_file.exists():
        df_stream = pd.read_csv(out_file)
        df_new = pd.concat([df_stream, pd.DataFrame(inject_rows)], ignore_index=True)
    else:
        df_new = pd.DataFrame(inject_rows)

    df_new.to_csv(out_file, index=False)
    logger.info('✓ Injected %d anomalies (severity=%.1f) into %s', num_inject, severity, out_file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num', type=int, default=10)
    parser.add_argument('--severity', type=float, default=5.0)
    parser.add_argument('--out', default='stream_results.csv')
    args = parser.parse_args()
    main(args.num, args.severity, args.out)
