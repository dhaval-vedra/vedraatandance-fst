# Vedra Attendance FST

<p align="center">
  <img src="./assets/vedra-banner.svg" alt="Vedra Attendance FST banner">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-00C7B7?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/AI%20Attendance-Secure%20%26%20Scalable-111827?style=for-the-badge" alt="AI Attendance">
  <img src="https://img.shields.io/badge/Status-Production%20Ready-10B981?style=for-the-badge" alt="Status">
</p>

<p align="center">
  A secure face-recognition attendance platform with auto-scaling workers, encrypted biometric storage, and a clean FastAPI service layer.
</p>

<p align="center">
  <strong>Suggested GitHub repository name:</strong> <code>vedra-attendance-fst</code>
</p>

---

## Overview

Vedra Attendance FST is a modern attendance system built around face recognition, secure data handling, and high-traffic readiness.

It is designed for:

- Offices and teams
- Colleges and institutions
- Attendance kiosks and internal admin tools
- Private deployments that need encrypted biometric storage

The project ships with:

- A secure FastAPI backend
- Auto-scaling load balancer mode
- Direct single-server mode for development
- Optional encrypted face embeddings and samples
- CSV-based reporting and attendance history
- Support for optional AI model files when available

---

## Why This Project Stands Out

<table>
  <tr>
    <td><strong>Secure by design</strong><br>API key protection, AES-backed storage, and encrypted biometric assets.</td>
    <td><strong>Scalable</strong><br>Load balancer mode can spawn workers automatically based on traffic.</td>
  </tr>
  <tr>
    <td><strong>Production friendly</strong><br>FastAPI, async locks, background execution, and clear startup flows.</td>
    <td><strong>Flexible</strong><br>Runs with or without model files, so the service still starts cleanly in dev.</td>
  </tr>
</table>

---

## Key Features

- Face registration with multiple samples
- Face recognition-based attendance marking
- Manual attendance fallback
- User management APIs
- Daily, monthly, and user-wise attendance reports
- Optional API-key authentication
- AES-256 style encrypted storage via Fernet
- Secure image and embedding handling
- Auto-scaling worker orchestration
- Cross-platform startup scripts for Windows and Linux/macOS

---

## Architecture At A Glance

```text
Client / Browser
      |
      v
Load Balancer :8000
      |
      +--> Worker :8001
      +--> Worker :8002
      +--> Worker :8003
      +--> Worker :8004
```

### Modes

| Mode | Command | Use Case |
|------|---------|----------|
| Auto-scaling mode | `python start.py` | Recommended for production-style usage |
| Direct mode | `python start.py --direct` | Best for development and local testing |

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| API | FastAPI, Uvicorn |
| CV / AI | OpenCV, NumPy, optional TensorFlow, optional FAISS |
| Security | Cryptography, API key header protection |
| Concurrency | asyncio, ThreadPoolExecutor |
| Data | CSV files, encrypted `.npz` / `.enc` storage |

---

## Setup and Quick Start

### 1) Clone the repository

```bash
git clone https://github.com/dhaval-vedra/vedraatandance-fst.git
cd vedraatandance-fst
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Start the app

#### Recommended: auto-scaling mode

```bash
python start.py
```

Open:

- `http://localhost:8000`
- `http://localhost:8000/__lb_status`

#### Development mode: direct server

```bash
python start.py --direct
```

### 3) Windows helper

```bat
start.bat
```

### 4) Linux / macOS helper

```bash
chmod +x start.sh && ./start.sh
```

---

## Optional AI Models

The app can start without model files, but face recognition features will be limited until models are provided.

Set these environment variables when you have the model files:

| Variable | Purpose |
|----------|---------|
| `VEDRA_DETECTION_MODEL` | Face detection TFLite model |
| `VEDRA_LANDMARK_MODEL` | Face landmark TFLite model |
| `VEDRA_MFN_FLOAT32` | MobileFaceNet float32 model |
| `VEDRA_MFN_INT8` | MobileFaceNet int8 model |

Example:

```bash
# Windows
set VEDRA_DETECTION_MODEL=C:\models\face_detection_full_range.tflite
set VEDRA_LANDMARK_MODEL=C:\models\face_landmark.tflite
set VEDRA_MFN_FLOAT32=C:\models\mobilefacenet_float32.tflite
set VEDRA_MFN_INT8=C:\models\MobileFaceNet.tflite

# Linux / macOS
export VEDRA_DETECTION_MODEL=/models/face_detection_full_range.tflite
export VEDRA_LANDMARK_MODEL=/models/face_landmark.tflite
export VEDRA_MFN_FLOAT32=/models/mobilefacenet_float32.tflite
export VEDRA_MFN_INT8=/models/MobileFaceNet.tflite
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `LB_PORT` | `8000` | Load balancer entry port |
| `LB_MIN_WORKERS` | `1` | Minimum number of workers |
| `LB_MAX_WORKERS` | `4` | Maximum number of workers |
| `LB_SCALE_UP_RPS` | `10` | Add a worker above this request rate |
| `LB_SCALE_DOWN_RPS` | `3` | Scale down below this request rate |
| `LB_CHECK_INTERVAL` | `10` | Scaling check interval in seconds |
| `VEDRA_API_KEY` | none | Optional API key for protected endpoints |
| `VEDRA_SECURE_ENCRYPT_DB` | `false` | Enable encrypted database mode |
| `VEDRA_ENCRYPTION_KEY` | auto | Custom Fernet-compatible encryption key |

---

## API Highlights

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Service information |
| `GET` | `/health` | Health check |
| `GET` | `/__lb_status` | Load balancer status |
| `POST` | `/register` | Register a new user |
| `POST` | `/recognize` | Recognize face and mark attendance |
| `POST` | `/mark-attendance` | Manual attendance mark |
| `GET` | `/users` | List users |
| `GET` | `/users/{name}` | User details |
| `POST` | `/update-user` | Update user data |
| `DELETE` | `/user/{name}` | Delete a user |
| `GET` | `/attendance/today` | Today's attendance |
| `GET` | `/attendance/history/{name}` | Attendance history for a user |
| `GET` | `/reports/daily/{date}` | Daily attendance report |

---

## Project Structure

```text
vedra-ai-v6.2/
|-- start.py
|-- load_balancer.py
|-- v6_2_fapi_secure.py
|-- v6_2_vector_secure.py
|-- v6_1_vector.py
|-- csv/
|-- face_samples/
|-- face_embeddings_v6_secure_v2.enc
|-- face_embeddings_v6_v2.npz
`-- requirements.txt
```

---

## Security Notes

- Do not commit `secret.key` or any production API keys to a public repository.
- Treat encrypted face samples and embeddings as sensitive biometric data.
- Use `VEDRA_API_KEY` in production.
- Keep the model files and CSV exports under access control if this repo becomes public.

---

## Maintenance Notes

This repository is maintained by **Dhaval Vedra**.

- GitHub: `https://github.com/dhaval-vedra`

If you publish this project publicly, consider adding:

- A demo GIF or screenshot
- A `LICENSE` file
- A `.gitignore` tuned for runtime artifacts
- A short `docs/` folder for deployment notes

---

## Recommended Presentation Copy

If you want a cleaner public-facing identity, use this wording:

> **Vedra Attendance FST** is a secure, scalable face-recognition attendance platform built with FastAPI, encrypted storage, and auto-scaling worker support.

---

## License

Add the license that matches your distribution plan before publishing publicly.
