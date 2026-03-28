---
title: Email Triggering AI Bot
emoji: 📧
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
tags:
  - openenv
pinned: false
---

# 📧 OpenEnv — Email Triage Environment

## Overview & Motivation
Email triage is one of the most time-consuming tasks in enterprise workflows. Support teams, operations, and customer success teams spend hours manually reading, classifying, and responding to emails. This environment simulates that exact real-world task — enabling AI agents to learn how to triage emails accurately and efficiently.

This is a fully compliant **OpenEnv** environment built for the Scaler Hackathon.

---

## 🔁 OpenEnv Interface

| Endpoint | Method | Description |
|---|---|---|
| `/reset` | POST | Returns initial `Observation` with a random email task |
| `/step`  | POST | Takes an `Action`, returns `(Observation, Reward, done, info)` |
| `/state` | GET  | Returns current task ID and step count |

---

## 👁️ Observation Space

```python
Observation:
  email:
    id: str
    subject: str
    body: str
  step_count: int
```

---

## 🎮 Action Space

```python
Action:
  category: str        # bug | billing | feature | spam
  priority: str        # low | medium | high
  extracted_entities:  # {"keywords": ["list", "of", "entities"]}
    keywords: list
  response: str        # Natural language reply (15+ meaningful words)
```

---

## 🏆 Reward Function

Rewards partial progress — not binary win/lose:

| Component | Weight | Criteria |
|---|---|---|
| Category classification | 40% | Exact match with expected category |
| Priority assignment | 20% | Exact match with expected priority |
| Entity extraction | 20% | Keyword overlap with expected entities |
| Response quality | 20% | Length (15+ words) + relevance to email |

---

## 📋 Tasks

| ID | Difficulty | Description | Expected Category | Expected Priority |
|---|---|---|---|---|
| easy_1 | Easy | App crash on login | bug | high |
| medium_1 | Medium | Double charge refund request | billing | high |
| hard_1 | Hard | Feature suggestion with multiple entities | feature | medium |

---

## 📊 Baseline Scores

Baseline run using `gpt-3.5-turbo` via OpenAI API (seed=42):

| Task | Score |
|---|---|
| easy_1 | 0.80 |
| medium_1 | 0.90 |
| hard_1 | 0.70 |
| **Average** | **0.80** |

---

## 🚀 Setup & Usage

### Required Environment Variables

| Variable | Description |
|---|---|
| `API_BASE_URL` | LLM API endpoint (e.g. `https://api.openai.com/v1`) |
| `MODEL_NAME`   | Model identifier (e.g. `gpt-3.5-turbo`) |
| `HF_TOKEN`     | Your Hugging Face / API key |

Set these in your HF Space → Settings → Variables and secrets.

### Local

```bash
git clone https://github.com/Rosh-h/email-triggering-ai-bot
cd email-triggering-ai-bot

pip install -r requirements.txt

# Run Streamlit UI only
streamlit run app.py

# Run FastAPI server only (OpenEnv REST API on port 8000)
uvicorn server:app --host 0.0.0.0 --port 8000

# Run both together (same as Docker)
bash start.sh

# Run inference script
export API_BASE_URL=https://api.openai.com/v1
export MODEL_NAME=gpt-3.5-turbo
export HF_TOKEN=your_key_here
python inference.py
```

### Docker

```bash
docker build -t email-triage-env .
docker run -p 7860:7860 -p 8000:8000 \
  -e API_BASE_URL=https://api.openai.com/v1 \
  -e MODEL_NAME=gpt-3.5-turbo \
  -e HF_TOKEN=your_key \
  email-triage-env
```

### Validate with OpenEnv

```bash
openenv validate .
```

---

## 📁 Project Structure

```
openenv-email-triage/
├── env/
│   ├── __init__.py
│   ├── environment.py   # Core OpenEnv interface
│   ├── models.py        # Pydantic models
│   ├── tasks.py         # 3 tasks (easy/medium/hard)
│   └── graders.py       # Deterministic reward graders
├── app.py               # Streamlit UI (port 7860)
├── server.py            # FastAPI REST API — POST /reset /step  GET /state (port 8000)
├── inference.py         # Inference script (required by hackathon spec)
├── baseline.py          # Original baseline script
├── start.sh             # Starts FastAPI + Streamlit together
├── Dockerfile
├── requirements.txt
└── openenv.yaml
```
