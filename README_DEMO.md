Demo instructions: FastAPI worker + async coordinator

1) Install environment (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

2) Start two worker instances in separate terminals:

```powershell
# Terminal 1
python worker_app.py --port 8001

# Terminal 2
python worker_app.py --port 8002
```

3) Run the coordinator to simulate distributed requests and generate `stream_results.csv`:

```powershell
python coordinator.py --workers http://localhost:8001 http://localhost:8002 --num-requests 500 --concurrency 50 --output stream_results.csv
```

4) Run the evaluator to generate plots from `stream_results.csv`:

```powershell
python evaluate.py
```

Notes:
- `multivariate_results.csv` must exist in the workspace; it is produced by `python main.py`.
- For a live multi-machine demo, run `worker_app.py` on different machines and pass their URLs to `coordinator.py`.

Controller web UI
-----------------

You can use a lightweight controller UI to start/stop workers and run the coordinator from your browser.

1) Start the controller service:

```powershell
python controller.py
```

2) Open the UI in your browser:

http://localhost:7000/

The UI has buttons to start/stop two local worker instances and to launch the coordinator with configurable request count and concurrency. Logs and process status are shown in the page.
