# 🏥 Intermediate Agent — Multi-Specialist Medical Consultation

Supervisor LLM routes a medical case to the most relevant specialists, runs them **in parallel**, and synthesizes their findings into one clinical summary.

---

## How It Works

```
Medical Case → Supervisor → [Specialist 1 | Specialist 2 | ... | Specialist N] → Aggregator → Summary
```

- **Supervisor** picks the most relevant specialists from a pool of 20
- All specialists analyze the case **simultaneously**
- **Aggregator** synthesizes everything into one integrated summary
- Sidebar slider controls how many specialists to consult (1–20)

---

## Quickstart

### 1. Create your `.env` file

```env
GROQ_API_KEY=gsk_...your_key_here...
LLM_MODEL=groq/llama-3.3-70b-versatile
```

> Get a free Groq API key at https://console.groq.com

### 2. Install dependencies with uv

```bash
cd api
uv venv --python 3.11
source .venv/bin/activate      # Mac / Linux
# .venv\Scripts\activate       # Windows
uv pip compile requirements.txt -o requirements.lock
uv pip sync requirements.lock
```

### 3. Run with Docker

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| 🖥️ Streamlit UI | http://localhost:8501 |
| 📡 API docs | http://localhost:8000/docs |

---

## Stopping & Restarting

```bash
docker compose down                 # stop
docker compose restart api          # after code changes
docker compose up --build           # full rebuild
```

---

## Troubleshooting

| Problem | Solution |
|---|---|
| UI not loading | Check `docker compose up` is running |
| Request timed out | Reduce number of specialists in the slider |
| Invalid API key | Check `.env` and restart containers |
| Code changes not reflected | `docker compose restart api` |