# Customer Churn Retention Agent (Project 6)
A LangGraph agent with three tools: a churn classifier, ChromaDB policy search and a Neo4j offer graph.
Educational project: all offers and policies are fictional, and churn scores are estimates.

![Architecture](docs/architecture.png)

## Setup (Python 3.11 or 3.12)
1. `python -m venv .venv`
2. Activate: `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate`
3. `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and fill it in (LLM key and Neo4j details).
   For Groq or Ollama, change the provider package in `requirements.txt` and the key.
5. Start Neo4j (Aura instance or local server).

## Build and run (from the project root)
    python src/train.py          # train and save models/churn.joblib
    python src/rag.py            # build chroma_db/ (downloads the embedding model once)
    python src/graph_tool.py     # Neo4j setup script
    python src/check_tools.py    # each tool on its own
    python src/main.py           # chat with the agent
    python src/run_scenarios.py  # writes docs/test_logs.md

Offline tests (no key or server needed): `python tests/test_offline.py`

## Tools
| Tool | Input | Output |
|---|---|---|
| predict_churn | customer ID and/or attributes | churn score, risk level |
| search_policies | question | top passages with source file |
| find_offers | customer ID or attributes | eligible and ineligible offers with reasons |

## Agent loop
At most 5 iterations (one LLM decision each). The 5th has no tools, so it must report findings
and what is unresolved. Each tool result goes back to the LLM as JSON. Logs: `logs/agent.log`.

## Model
Logistic regression with balanced classes. On a 20% test split: ROC-AUC 0.84, churner recall 0.78,
precision 0.50, accuracy 0.74. The score is not a calibrated probability.

## Limitations
Command-line only. Conversation memory is lost on exit. Offers are not taken from real data.
