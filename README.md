# Autonomous Data Analyst

An AI-powered data analysis workspace that lets you upload a CSV or Excel file and ask questions in plain language. A LangGraph workflow plans and executes constrained analyses, creates charts, and reviews its answer. FastAPI streams progress to a React dashboard, with conversation history saved locally.

## Features

- **CSV and Excel uploads:** Inspect a dataset profile, missing values, column types, and a preview.
- **Natural language analysis:** Ask questions about summaries, correlations, grouped results, or selected data.
- **Constrained execution:** Run generated analyses through allowlisted Pandas and DuckDB operations rather than arbitrary Python code.
- **Charts and evidence:** Review Plotly visualizations and the computed rows behind an answer.
- **Self-review workflow:** A critic checks the response and can request another analysis attempt, up to three attempts.
- **Streaming dashboard:** Follow workflow progress in the browser while FastAPI sends newline-delimited JSON events.
- **Local conversation history:** SQLite stores questions and results by browser session and dataset.

## Workflow

```mermaid
flowchart TD
    A[Upload CSV or XLSX] --> B[Profile dataset]
    B --> C[Ask a question]
    C --> D[Check request and feasibility]
    D --> E[Plan analysis with Groq]
    E --> F[Execute constrained operations]
    F --> G[Create charts]
    G --> H{Critic review}
    H -->|Needs revision and attempts remain| E
    H -->|Approved or retry limit reached| I[Stream answer and save history]
```

## Tech Stack

- Python, FastAPI, and Uvicorn
- Pandas, DuckDB, and SQLGlot
- LangGraph and LangChain Groq
- Groq API for structured planning and review
- React, Vite, and Plotly.js
- SQLite for local conversation history

## Getting Started

### Prerequisites

- Python 3.12 or 3.13
- Node.js and npm
- A [Groq API key](https://console.groq.com/keys)

### 1. Clone the repository

```bash
git clone https://github.com/mohamedhazem889/Autonomous-Data-Analyst.git
cd Autonomous-Data-Analyst
```

### 2. Set up the backend (Windows PowerShell)

From the project root, create a virtual environment and install the Python dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your Groq API key to `.env`:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Start the backend from the project root:

```powershell
python -m uvicorn backend.app:app --reload
```

### 3. Set up the frontend

Open a second terminal at the project root:

```powershell
cd frontend
npm install
npm run dev
```

### 4. Open the application

- Dashboard: http://localhost:5173
- API documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/api/health

Upload `data/sample_sales.csv` and try a question such as “Compare revenue by category” or “What is the correlation between discount and profit?”

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `GROQ_API_KEY` | — | Required API key used for model requests. |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq model used for structured analysis and review. |

The Vite development server proxies `/api` requests to `http://127.0.0.1:8000`.

## Limitations

- This is a local MVP and does not include production authentication or deployment configuration. The browser session token acts as a bearer capability.
- CSV and XLSX uploads are limited to 20 MB, 200,000 rows, and 100 columns. XLSX imports read the first worksheet only.
- Analysis results are capped at 1,000 rows per operation. Charts and conclusions can reflect that limited result set.
- SQL is restricted to a SELECT grammar and allowlisted functions, but there is no hard query timeout or process isolation.
- Dataset summaries, conversation history, and computed results are sent to Groq. Avoid uploading sensitive data unless you are authorized to share it.
- Uploaded datasets and SQLite history are stored locally under `storage/`; the directory is excluded from Git.
- A valid Groq API key, network access, and an available compatible model are required for AI analysis.
