# AI Company Brochure Generator

A Day 5 course-aligned company brochure generator powered by local Ollama.

## Files
- `company_brochure_generator.ipynb` — run the workflow step by step in Jupyter.
- `scraper.py` — website scraping functions used by the notebook.
- `requirements.txt` — Python dependencies.

## Requirements
- Python installed
- Ollama installed and running
- The local model `llama3.2:latest` pulled in Ollama

## Setup (Windows PowerShell)

Open this folder in VS Code, then open the terminal in this folder.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama list
```

If `llama3.2:latest` is not listed, run:

```powershell
ollama pull llama3.2:latest
```

Start Jupyter:

```powershell
jupyter notebook
```

Open `company_brochure_generator.ipynb` and run the cells from top to bottom.

## Ollama only — no OpenAI cloud API

The notebook uses the OpenAI Python client only as a compatible interface to Ollama's local endpoint:

`http://localhost:11434/v1`

The `api_key="ollama"` value is a placeholder required by the client library. It is not an OpenAI key. No OpenAI credits or cloud API calls are used.
