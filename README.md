# AI Agent Based Chatbot

A local AI agent that answers questions about your own PDF documents. A LangChain ReAct agent running on Ollama (Llama 3) decides, for each question, whether to search your documents in ChromaDB or to use a calculator.

Everything runs on your machine. No API key is needed.

## How it works

```mermaid
flowchart LR
    Q[Question] --> A[ReAct agent<br/>Llama 3 on Ollama]
    A -- "needs your documents" --> R[PersonalNotesRetriever]
    R --> C[(ChromaDB)]
    A -- "needs arithmetic" --> K[Calculator]
    R --> A
    K --> A
    A --> O[Answer]
```

1. **Index.** `utils/embedder.py` reads every PDF in `data/`, splits the text into 1,000-character chunks, embeds them with Ollama and stores them in ChromaDB under `embeddings/chroma`.
2. **Reason.** The agent (zero-shot ReAct) reads the question and the tool descriptions, then picks a tool.
3. **Act.** It calls the tool, reads the result and repeats until it can answer.

| Tool | What it does |
| --- | --- |
| `PersonalNotesRetriever` | Finds the most relevant chunks of your documents in ChromaDB and returns the top 3 |
| `Calculator` | Evaluates a basic arithmetic expression |

## Tech stack

- **Agent:** LangChain (`initialize_agent`, zero-shot ReAct)
- **LLM and embeddings:** Ollama with `llama3`
- **Vector store:** ChromaDB
- **PDF parsing:** PyPDF2
- **UI:** Streamlit
- **Language:** Python

## Project structure

```
├── main.py                  # Command-line chat with the agent
├── ui/
│   └── app.py               # Streamlit UI
├── agents/
│   └── tools.py             # Retriever and calculator tools
├── models/
│   └── ollama_model.py      # Ollama LLM setup
├── utils/
│   ├── embedder.py          # Builds the ChromaDB index from data/
│   └── data_loader.py       # PDF loading and chunking helper
├── data/                    # Your PDF documents
├── embeddings/chroma/       # Persisted vector store
└── requirements.txt
```

## Setup

1. Install [Ollama](https://ollama.com) and pull the model:

   ```bash
   ollama pull llama3
   ```

2. Clone the repository and install the dependencies:

   ```bash
   git clone https://github.com/Aniketjadon14/AI-Agent-Based-Chatbot.git
   cd AI-Agent-Based-Chatbot

   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. Put your PDF files in `data/`, then build the index from the project root:

   ```bash
   python utils/embedder.py
   ```

To use a different Ollama model for the agent, add a `.env` file:

```
OLLAMA_MODEL_NAME=llama3
```

## Run

Command line:

```bash
python main.py
```

Streamlit UI:

```bash
streamlit run ui/app.py
```

## Notes

- Re-run `python utils/embedder.py` whenever you add or change files in `data/`.
- The calculator sanitizes its input and then uses Python's `eval`, so it is meant for local use only.
- Do not commit private documents: anything in `data/` and `embeddings/` is public if this repository is public.

## Roadmap

- Add conversation memory
- Add more tools, such as web search
- Show the retrieved sources next to each answer
