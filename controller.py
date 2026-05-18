import os
import sys
import subprocess
import logging
from typing import Dict, Optional, List
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn
import httpx
import random
import math

# Logging setup
logger = logging.getLogger('controller')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | [CONTROLLER] | %(levelname)-7s | %(message)s',
    datefmt='%H:%M:%S'
)

app = FastAPI()
ROOT = os.path.dirname(os.path.abspath(__file__))
PROCESSES: Dict[str, subprocess.Popen] = {}
WORKER_PORTS = [8001, 8002]

# Serve static files
static_path = os.path.join(ROOT, 'static')
if os.path.exists(static_path):
    app.mount('/static', StaticFiles(directory=static_path), name='static')

# Metrics tracking for demo
METRICS_STATE = {
    'healthy_readings': [],
    'failure_readings': [],
    'anomaly_count': 0,
    'severity_level': 0.0,
    'injection_active': False
}


class CoordinatorParams(BaseModel):
    num_requests: int = 300
    concurrency: int = 20
    workers: Optional[List[str]] = None


# ============================================================================
# UI & Health
# ============================================================================

@app.get('/')
def index():
    """Serve the frontend UI"""
    index_path = os.path.join(ROOT, 'static', 'index.html')
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail='frontend not found')
    return FileResponse(index_path, media_type='text/html')


@app.get('/demo')
def demo():
    """Serve the demo UI"""
    demo_path = os.path.join(ROOT, 'static', 'demo.html')
    if not os.path.exists(demo_path):
        raise HTTPException(status_code=404, detail='demo not found')
    return FileResponse(demo_path, media_type='text/html')


@app.get('/health')
def health():
    """Health check"""
    return {'status': 'ok', 'controller': 'running'}


@app.get('/get_metrics')
def get_metrics(phase: str = 'healthy'):
    """Get metrics for the demo UI"""
    from datetime import datetime
    
    if phase == 'healthy':
        # Generate healthy baseline metrics
        cpu = random.uniform(20, 35)
        latency = random.uniform(2, 5)
        anomalies = 0 if random.random() > 0.1 else 1
        # Use sigmoid for probability with low baseline
        probability = 1 / (1 + math.exp(-(-2 + random.uniform(-0.5, 0.5))))
        probability = min(0.2, probability)
    else:
        # Generate failure metrics (higher values)
        cpu = random.uniform(70, 95)
        latency = random.uniform(50, 100)
        anomalies = random.randint(10, 25)
        probability = random.uniform(0.7, 0.95)
    
    return {
        'phase': phase,
        'cpu': cpu,
        'latency': latency,
        'anomalies': anomalies,
        'probability': probability,
        'timestamp': datetime.now().isoformat()
    }


# ============================================================================
# Worker Management
# ============================================================================

@app.post('/start_workers')
def start_workers(ports: Optional[List[int]] = None):
    """Start worker instances on specified ports (default: 8001, 8002)"""
    if ports is None:
        ports = WORKER_PORTS
    
    started = []
    for port in ports:
        key = f'worker:{port}'
        
        # Check if already running
        if key in PROCESSES and PROCESSES[key].poll() is None:
            logger.info('START WORKERS | port:%d | already running | pid:%d', port, PROCESSES[key].pid)
            started.append({'port': port, 'status': 'already_running', 'pid': PROCESSES[key].pid})
            continue
        
        # Start new worker
        cmd = [sys.executable, os.path.join(ROOT, 'worker_app.py'), '--port', str(port)]
        try:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            PROCESSES[key] = proc
            logger.info('START WORKERS | port:%d | started | pid:%d', port, proc.pid)
            started.append({'port': port, 'status': 'started', 'pid': proc.pid})
        except Exception as e:
            logger.error('START WORKERS | port:%d | failed | error:%s', port, str(e))
            started.append({'port': port, 'status': 'failed', 'error': str(e)})
    
    return JSONResponse({'workers': started, 'count': len(started)})


@app.post('/stop_workers')
def stop_workers():
    """Stop all running worker instances"""
    stopped = []
    keys = [k for k in PROCESSES.keys() if k.startswith('worker:')]
    
    for key in keys:
        proc = PROCESSES.pop(key, None)
        if proc is None:
            continue
        
        port = key.split(':')[1]
        try:
            proc.terminate()
            proc.wait(timeout=5)
            logger.info('STOP WORKERS | port:%s | terminated', port)
            stopped.append({'key': key, 'status': 'terminated'})
        except subprocess.TimeoutExpired:
            proc.kill()
            logger.warning('STOP WORKERS | port:%s | killed (timeout)', port)
            stopped.append({'key': key, 'status': 'killed'})
        except Exception as e:
            logger.error('STOP WORKERS | port:%s | error:%s', port, str(e))
            stopped.append({'key': key, 'status': 'error', 'error': str(e)})
    
    return JSONResponse({'stopped': stopped, 'count': len(stopped)})


# ============================================================================
# Coordinator Management
# ============================================================================

@app.post('/start_coordinator')
def start_coordinator(params: CoordinatorParams):
    """Start the coordinator process"""
    key = 'coordinator'
    
    # Check if already running
    if key in PROCESSES and PROCESSES[key].poll() is None:
        raise HTTPException(status_code=400, detail='coordinator already running')
    
    workers = params.workers or [f'http://localhost:{p}' for p in WORKER_PORTS]
    num_req = params.num_requests
    conc = params.concurrency
    
    cmd = [
        sys.executable,
        os.path.join(ROOT, 'coordinator.py'),
        '--workers', *workers,
        '--num-requests', str(num_req),
        '--concurrency', str(conc),
    ]
    
    try:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        PROCESSES[key] = proc
        logger.info('START COORDINATOR | num_requests:%d | concurrency:%d | pid:%d', num_req, conc, proc.pid)
        return {
            'status': 'started',
            'pid': proc.pid,
            'num_requests': num_req,
            'concurrency': conc,
            'workers': workers
        }
    except Exception as e:
        logger.error('START COORDINATOR | failed | error:%s', str(e))
        raise HTTPException(status_code=500, detail=f'Failed to start coordinator: {str(e)}')


@app.post('/stop_coordinator')
def stop_coordinator():
    """Stop the coordinator process"""
    key = 'coordinator'
    
    if key not in PROCESSES:
        raise HTTPException(status_code=400, detail='coordinator not running')
    
    proc = PROCESSES.pop(key)
    try:
        proc.terminate()
        proc.wait(timeout=5)
        logger.info('STOP COORDINATOR | terminated')
        return {'status': 'terminated'}
    except subprocess.TimeoutExpired:
        proc.kill()
        logger.warning('STOP COORDINATOR | killed (timeout)')
        return {'status': 'killed'}
    except Exception as e:
        logger.error('STOP COORDINATOR | error:%s', str(e))
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Failure Injection
# ============================================================================

@app.post('/inject_failure')
def inject_failure(num: int = 3, severity: float = 10.0):
    """Inject synthetic anomalies into the stream"""
    key = 'injector'
    
    cmd = [
        sys.executable,
        os.path.join(ROOT, 'failure_injector.py'),
        '--num', str(num),
        '--severity', str(severity)
    ]
    
    try:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        PROCESSES[key] = proc
        METRICS_STATE['injection_active'] = True
        METRICS_STATE['anomaly_count'] = num
        METRICS_STATE['severity_level'] = severity
        logger.info('INJECT FAILURE | num:%d | severity:%.1f | pid:%d', num, severity, proc.pid)
        return {
            'status': 'injecting',
            'message': f'✓ Injecting {num} anomalies (severity={severity})',
            'pid': proc.pid,
            'num_anomalies': num,
            'severity': severity
        }
    except Exception as e:
        logger.error('INJECT FAILURE | error:%s', str(e))
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Prediction
# ============================================================================

@app.get('/predict_failure')
def predict_failure(index: Optional[int] = None, worker: Optional[str] = None):
    """Proxy predict_failure to a worker. If index is omitted, pick random."""
    import pandas as pd
    
    # Load available indices
    multi_path = os.path.join(ROOT, 'multivariate_results.csv')
    if not os.path.exists(multi_path):
        raise HTTPException(status_code=500, detail='multivariate_results.csv missing')
    
    df = pd.read_csv(multi_path)
    if index is None:
        if 'index' in df.columns:
            index = int(random.choice(df['index'].tolist()))
        else:
            index = int(random.randint(0, len(df) - 1))
    
    # Pick worker
    target_worker = worker or 'http://localhost:8001'
    
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.post(
                f"{target_worker}/predict_failure",
                json={'index': int(index)}
            )
            resp.raise_for_status()
            return resp.json()
    except httpx.ConnectError:
        logger.error('PREDICT FAILURE | worker offline | target:%s', target_worker)
        raise HTTPException(status_code=502, detail=f'Worker unavailable: {target_worker}')
    except Exception as e:
        logger.error('PREDICT FAILURE | error:%s', str(e))
        raise HTTPException(status_code=502, detail=str(e))


# ============================================================================
# Status
# ============================================================================

@app.get('/status')
def status():
    """Get status of all managed processes"""
    statuses = {}
    coordinator_running = False
    workers_running = 0
    
    for key, proc in list(PROCESSES.items()):
        running = proc.poll() is None
        statuses[key] = {'running': running, 'pid': proc.pid}
        
        if key == 'coordinator':
            coordinator_running = running
        elif key.startswith('worker:'):
            if running:
                workers_running += 1
        
        # Clean up finished processes
        if not running:
            PROCESSES.pop(key, None)
    
    return {
        'processes': statuses,
        'coordinator_running': coordinator_running,
        'workers_running': workers_running,
        'total_workers': len(WORKER_PORTS)
    }


# ============================================================================
# Startup/Shutdown Hooks
# ============================================================================

@app.on_event('shutdown')
def shutdown_event():
    """Clean up all processes on shutdown"""
    logger.info('SHUTDOWN | cleaning up processes...')
    for key, proc in list(PROCESSES.items()):
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except:
                proc.kill()
    logger.info('SHUTDOWN | complete')


# ============================================================================
# Main
# ============================================================================

if __name__ == '__main__':
    logger.info('STARTUP | controller starting on http://0.0.0.0:7000')
    uvicorn.run(
        'controller:app',
        host='0.0.0.0',
        port=7000,
        log_level='info'
    )
