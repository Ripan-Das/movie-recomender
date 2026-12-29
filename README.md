# Movie Recommendation Search (`search_movie.py`)

A Retrieval-Augmented Generation (RAG) script that searches a local movie vector database and generates recommendations or answers using a Groq-hosted LLM constrained to the retrieved movie context.

## How It Works

The `searcher(q)` function in `search_movie.py` performs the following steps:

1. **Configuration**: Loads `GROQ_API_KEY` from a `.env` file via `python-dotenv` and initializes `ChatGroq` (`model="openai/gpt-oss-120b"`, `temperature=0.1`, `max_tokens=512`).
2. **Query Embedding**: Encodes the input query `q` using `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")`.
3. **Vector Retrieval**: Connects to the persistent ChromaDB store at `./chroma_db`, opens the `"movies_data"` collection, and retrieves the top `3` matching movie document chunks (`n_results=3`).
4. **Context-Grounded Generation**: Joins the retrieved chunks into a prompt instructing the LLM to answer the query using only the provided context, then returns `response.content`.

## Prerequisites

- **Python 3**
- **Dependencies**:
  ```bash
  pip install sentence-transformers langchain-groq chromadb python-dotenv
  ```
- **Environment Variable**: Create a `.env` file in the project root with your Groq API key:
  ```env
  GROQ_API_KEY=your_groq_api_key_here
  ```
- **Vector Database**: Ensure `./chroma_db` exists and contains the `"movies_data"` collection (generated from `movies.csv` via `movie_data.ipynb`).

## Usage

Run the script directly to execute the built-in sample query (`"suggest me some funny movie titles"`):

```bash
python search_movie.py
```

Or import and call `searcher` with your own query:

```python
from search_movie import searcher

result = searcher("suggest some sci-fi movies about space travel")
print(result)
```

## Project Files

| File / Directory | Description |
| --- | --- |
| `search_movie.py` | Main RAG search script defining `searcher(q)` |
| `movie_data.ipynb` | Notebook for loading `movies.csv` and building the vector store |
| `movies.csv` | Source movie dataset (`title`, `overview`, `genre`) |
| `chroma_db/` | Persistent ChromaDB directory storing the `movies_data` collection |
| `.env` | Environment file storing `GROQ_API_KEY` |
