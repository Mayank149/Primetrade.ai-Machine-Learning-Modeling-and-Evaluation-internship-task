# Minimal MLOps Batch Job

A lightweight MLOps-style batch processing pipeline built in Python.

This project demonstrates:
- Deterministic execution using config + random seed
- Structured logging and metrics
- Rolling mean signal generation
- Robust validation and error handling
- Dockerized deployment

---

# Project Structure

```text
.
├── run.py
├── config.yaml
├── data.csv
├── requirements.txt
├── Dockerfile
├── README.md
├── metrics.json
└── run.log
```

---

# Requirements

- Python 3.9+
- Docker (optional for containerized execution)

---

# Local Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Run locally:

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

---

# Docker Setup

Build Docker image:

```bash
docker build -t mlops-task .
```

Run container:

```bash
docker run --rm mlops-task
```

---

# Processing Logic

1. Load YAML configuration
2. Validate dataset
3. Compute rolling mean on `close`
4. Generate binary trading signals

Signal logic:

```text
signal = 1 if close > rolling_mean
else 0
```

---

# Example metrics.json

```json
{
    "version": "v1",
    "rows_processed": 10000,
    "metric": "signal_rate",
    "value": 0.4987,
    "latency_ms": 125,
    "seed": 42,
    "status": "success"
}
```

---

# Logging

Logs are written to:

```text
run.log
```

Logs include:
- job lifecycle
- validation steps
- processing stages
- metrics summary
- exceptions/errors

---

# Error Handling

The pipeline gracefully handles:
- missing input files
- invalid CSV format
- empty datasets
- missing required columns
- invalid config structure

Structured error metrics are written even on failure.