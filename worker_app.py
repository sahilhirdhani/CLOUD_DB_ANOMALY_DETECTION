import argparse
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import logging

app = FastAPI()
logger = logging.getLogger('worker_app')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | [WORKER] | %(levelname)-7s | %(message)s',
    datefmt='%H:%M:%S'
)

class PredictRequest(BaseModel):
    index: int


DATA = None


@app.on_event("startup")
def load_data():
    global DATA
    try:
        df = pd.read_csv('multivariate_results.csv')
        df.set_index('index', inplace=True)
        DATA = df
        logger.info('✓ Data loaded | %d rows ready', len(df))
    except FileNotFoundError:
        DATA = None
        logger.warning('multivariate_results.csv not found at startup')


@app.get('/health')
def health():
    return {'status': 'ok', 'loaded': DATA is not None}


@app.post('/predict')
def predict(req: PredictRequest):
    if DATA is None:
        logger.error('✗ Data not loaded')
        raise HTTPException(status_code=500, detail='multivariate_results.csv not found')
    idx = req.index
    if idx not in DATA.index:
        logger.warning('index %s not found', idx)
        raise HTTPException(status_code=404, detail=f'index {idx} not found')
    row = DATA.loc[idx]
    out = {
        'index': int(idx),
        'cpu_value': float(row['cpu_value']),
        'recon_error': float(row['recon_error']),
        'threshold': float(row['threshold']),
        'is_anomaly': bool(row['is_anomaly']),
        'true_anomaly': bool(row['true_anomaly']),
    }
    logger.info('PREDICT | idx:%s | anomaly:%s | error:%.2f', idx, out['is_anomaly'], out['recon_error'])
    return out


@app.post('/predict_failure')
def predict_failure(req: PredictRequest):
    """Return a failure probability for the given index using recon_error vs threshold.

    Probability uses a sigmoid: prob = 1 / (1 + exp(-(recon_error - threshold)/scale))
    """
    import math

    if DATA is None:
        logger.error('predict_failure called but data not loaded')
        raise HTTPException(status_code=500, detail='multivariate_results.csv not found')
    idx = req.index
    if idx not in DATA.index:
        logger.warning('predict_failure: index %s not found', idx)
        raise HTTPException(status_code=404, detail=f'index {idx} not found')
    row = DATA.loc[idx]
    # prefer 'recon_error' and 'threshold' from multivariate_results.csv
    recon = float(row.get('recon_error', 0.0))
    thresh = float(row.get('threshold', 1.0)) if 'threshold' in row.index else 1.0
    # scale controls sensitivity
    scale = max(1.0, thresh * 0.1)
    score = (recon - thresh) / scale
    prob = 1.0 / (1.0 + math.exp(-score))
    logger.info('FAILURE | idx:%s | prob:%.2f%% | error:%.1f > thresh:%.1f', idx, prob*100, recon, thresh)
    return {'index': int(idx), 'recon_error': recon, 'threshold': thresh, 'failure_probability': prob}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run('worker_app:app', host='0.0.0.0', port=args.port, log_level='info')
