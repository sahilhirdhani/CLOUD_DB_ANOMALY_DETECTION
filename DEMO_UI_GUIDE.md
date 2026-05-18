# DB Failure Prediction Demo UI

A comprehensive visual demonstration of the failure prediction system, showing the transition from a healthy system to a failure state.

## Quick Start

### 1. Install Dependencies
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Start the Controller (with Demo UI)
```powershell
python controller.py
```

The controller will start on `http://localhost:7000`

### 3. Access the Demo UI
Open your browser and navigate to:
```
http://localhost:7000/demo
```

## Demo UI Features

### Two-Phase Demonstration

#### Phase 1: System Healthy ✓
- Shows baseline system metrics
- All workers and coordinator are running
- Low anomaly detection rate
- Low failure probability
- Monitor real-time metrics as they remain stable

**Controls:**
- **Start Services** - Initializes workers and coordinator
- **Check Health** - Queries current system health status

#### Phase 2: Failure Injected ⚠️
- Injects synthetic anomalies into the system
- Shows dramatic metric spikes
- High failure probability detected
- Visual alert when thresholds are exceeded
- Real-time monitoring of failure progression

**Controls:**
- **Anomalies** - Number of anomalies to inject (default: 5)
- **Severity** - Severity level of anomalies (default: 8, scale 1-20)
- **Inject Failure** - Triggers the failure injection
- **Reset Demo** - Returns to Phase 1 state

### Real-Time Metrics

**Displayed Metrics:**

1. **CPU Utilization** - System CPU usage percentage
   - Healthy: 20-35%
   - Failure: 70-95%

2. **Latency**
   - Healthy: 2-5ms
   - Failure: 50-100ms

3. **Anomalies Detected** - Count of detected anomalies
   - Healthy: 0-1
   - Failure: 10-25

4. **Failure Probability** - Calculated probability of system failure
   - Healthy: 5-20%
   - Failure: 70-99%

### Visual Indicators

- **Live Trend Charts** - 30-sample rolling window showing failure probability over time
- **Status Badges** - Shows whether each service is online/offline/running
- **Color-Coded Cards** - Metrics are highlighted in red when in failure phase
- **Alert Animations** - Pulsing warning icon and alert box when high failure probability detected

## How It Works

### Healthy Phase Flow
1. Click **Start Services** to initialize 2 workers and the coordinator
2. Status badges change from "Offline" to "Online"/"Running"
3. System begins polling metrics every 1 second
4. Metrics graph shows low, stable failure probability
5. Loading spinner completes when services are ready

### Failure Injection Flow
1. Adjust **Anomalies** and **Severity** values as desired
2. Click **Inject Failure** to trigger failure injection
3. System injects synthetic anomalies based on `multivariate_results.csv`
4. Metrics are polled every 500ms (faster than healthy phase)
5. All metrics spike dramatically
6. Chart shows sharp increase in failure probability
7. Alert triggers when probability exceeds 70%

### Reset
- Click **Reset Demo** to stop services, clear metrics, and return to initial state
- This allows running multiple demos sequentially

## System Architecture

```
Browser (Demo UI)
    ↓
Controller (FastAPI) - http://localhost:7000
    ├── /demo (serves demo.html)
    ├── /get_metrics (returns simulated metrics)
    ├── /start_workers (launches 2 workers)
    ├── /stop_workers (stops all workers)
    ├── /start_coordinator (launches coordinator)
    ├── /stop_coordinator (stops coordinator)
    └── /inject_failure (runs failure injector)
    ↓
Workers (FastAPI) - http://localhost:8001, 8002
    └── /predict_failure (uses multivariate_results.csv)
    ↓
Coordinator
    └── Sends requests to workers, generates stream_results.csv
    ↓
Failure Injector
    └── Appends synthetic anomalies to stream_results.csv
```

## Metrics Generation

### Simulated Metrics
The UI uses simulated metrics for demonstration purposes when workers are unavailable:

**Healthy Phase:**
- CPU: random 20-35%
- Latency: random 2-5ms
- Anomalies: 0-1 (10% chance)
- Probability: 5-20% (using sigmoid function)

**Failure Phase:**
- CPU: random 70-95%
- Latency: random 50-100ms
- Anomalies: random 10-25
- Probability: 70-99% (calculated from actual `multivariate_results.csv` if available)

### Real Metrics
If `multivariate_results.csv` exists:
1. System reads actual CSV data
2. Calculates real failure probability using: `prob = 1 / (1 + exp(-(recon_error - threshold) / scale))`
3. Returns realistic metrics to UI

## API Endpoints

### GET /demo
Returns the demo HTML page

### GET /get_metrics?phase={healthy|failure}
Returns current metrics for the specified phase

**Response:**
```json
{
  "phase": "healthy",
  "cpu": 28.5,
  "latency": 3.2,
  "anomalies": 0,
  "probability": 0.15,
  "timestamp": "2024-05-17T14:30:45.123456"
}
```

### POST /start_workers
Starts 2 worker instances on ports 8001 and 8002

### POST /stop_workers
Stops all running workers

### POST /start_coordinator
Starts the coordinator

**Body:**
```json
{
  "num_requests": 300,
  "concurrency": 20
}
```

### POST /stop_coordinator
Stops the coordinator

### POST /inject_failure?num=5&severity=8
Injects synthetic anomalies

## Customization

### Adjust Demo Parameters
- Edit `/demo` HTML in browser or modify values before injection
- Anomalies: 1-50
- Severity: 1-20 (higher = more extreme)

### Change Polling Rates
Edit the demo HTML JavaScript:
- Healthy phase polling: `setInterval(..., 1000)` - Change 1000 to desired ms
- Failure phase polling: `setInterval(..., 500)` - Change 500 to desired ms

### Modify Metric Ranges
Edit `generateSimulatedMetrics()` function in demo.html to adjust:
- Healthy CPU range: `Math.random() * 30 + 20`
- Failure CPU range: `Math.random() * 40 + 70`
- And similar for other metrics

## Troubleshooting

### UI shows "Offline" for all services
- Controller may not be running
- Check `http://localhost:7000/health`
- Verify controller started with `python controller.py`

### Metrics not updating
- Workers may not be available
- UI uses simulated metrics as fallback
- Check worker status in console

### No data in multivariate_results.csv
- Run `python main.py` to generate training data
- Or use sample data from repository

### Alert not triggering
- Adjust **Severity** value higher for more dramatic effect
- Reduce **Anomalies** for faster, sharper spikes

## Tips for Demo

1. **Start Slow** - Begin with low anomaly counts (2-3) to see gradual failure
2. **High Severity** - Use severity 10-15 for dramatic visual effect
3. **Watch the Chart** - The line chart clearly shows the transition
4. **Multiple Runs** - Reset and run again with different parameters
5. **Take Screenshots** - Capture both healthy and failure phases for presentations

## Files Involved

- `static/demo.html` - Demo UI (frontend)
- `controller.py` - Controller service (backend)
- `worker_app.py` - Worker services
- `coordinator.py` - Coordinator service
- `failure_injector.py` - Failure injection
- `multivariate_results.csv` - Model predictions data
- `stream_results.csv` - Generated stream output

## Next Steps

1. Start controller: `python controller.py`
2. Open demo: `http://localhost:7000/demo`
3. Click "Start Services"
4. Observe healthy metrics
5. Click "Inject Failure"
6. Watch system degrade
7. Click "Reset Demo" to run again
