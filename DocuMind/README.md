# DocuMind - Intelligent Document Assistant

A professional-grade AI agent designed to help users interact with, summarize, and analyze PDF and TXT documents using local LLMs and semantic search.

## Features
- **Chat with Documents**: Ask questions and get grounded answers.
- **Summarization**: Generate short or detailed summaries.
- **Information Extraction**: Identify names, dates, and figures.
- **Study Aids**: Generate MCQs and structured study notes.
- **Comparison**: Compare two uploaded documents side-by-side.
- **Source Grounding**: Every answer includes specific excerpts and page numbers.

## Technology Stack
- **Language**: Python
- **Frontend**: Streamlit
- **Processing**: PyMuPDF
- **Embeddings**: Sentence Transformers
- **Vector Store**: FAISS
- **LLM**: Ollama (Gemma 4:12B)
- **Database**: SQLite

## Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/your-repo/DocuMind.git
   cd DocuMind
   ```
2. Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Configure environment:
   ```bash
   cp .env.example .env
   ```
5. Ensure Ollama is running and the model is downloaded:
   ```bash
   ollama pull gemma4:12b
   ```
6. Run the application:
   ```bash
   streamlit run app.py
   ```

## Configuration
Set the following in `.env`:
- `OLLAMA_MODEL`: The model you wish to use (e.g., `gemma4:12b`).
- `EMBEDDING_MODEL`: The model used for generating vector embeddings.
