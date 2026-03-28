#!/bin/bash
set -e

# Start FastAPI (OpenEnv REST API) in the background on port 8000
uvicorn server:app --host 0.0.0.0 --port 8000 &

# Start Streamlit UI on port 7860 (HF Spaces primary port)
exec streamlit run app.py \
  --server.port=7860 \
  --server.address=0.0.0.0 \
  --server.headless=true \
  --server.enableCORS=false
