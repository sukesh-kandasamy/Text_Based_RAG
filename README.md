# DocRAG Studio

A lightweight FastAPI app that lets you upload a PDF and chat with grounded answers using a simple text based RAG pipeline.

## Features
- PDF upload and processing
- Chunked retrieval with ChromaDB
- OpenAI-powered responses
- Clean, responsive UI for demos and internal tools

## Tech Stack
- FastAPI
- Uvicorn
- ChromaDB
- PyPDF2
- OpenAI API SDK
- Ngrok

## Project Structure
- `main.py` FastAPI app, routes, and ngrok startup
- `rag_connector.py` PDF parsing, chunking, vector storage, and LLM calls
- `templates/index.html` UI
- `uploads/` Uploaded files

## Screenshots

### 1. Upload Panel — Uploading a PDF
![Upload Panel](screenshots/upload_screen.png)
> The upload panel lets you drag and drop or browse for a PDF file. Once selected, clicking **Upload** sends the file to the backend for parsing and chunking. A success message confirms when the document is ready to query.

---

### 2. Chat Panel — Asking Questions
![Chat Panel](screenshots/chat_screen.png)
> After uploading, switch to the chat panel and type your question. The app retrieves the most relevant chunks from ChromaDB and passes them to the LLM, returning a grounded answer based on the document's content.


### 3. Folder Structure
![Folders](screenshots/folder_structure.png)
> The project is organized into a clean, minimal structure. `main.py` handles routing and server startup, `rag_connector.py` manages PDF parsing and vector storage, and the `templates/` folder holds the UI. Uploaded files are saved to `uploads/` and ChromaDB persists its index under the configured `chroma-db/` directory.
---

## Setup
1. Create a virtual environment and activate it.
2. Install dependencies.
```bash
pip install fastapi uvicorn pyngrok PyPDF2 chromadb openai python-multipart Jinja2
```

3. Create a `.env` file with the required keys.
```bash
OPENAI_API_KEY=your_openai_api_key
NGROK_AUTH_TOKEN=your_ngrok_auth_token
CHROMA_DB_NAME=your_chroma_db_name
CHROMA_COLLECTION_NAME=your_chroma_collection_name
CHROMA_FOLDER_NAME=your_chroma_folder_name
```

## Run
```bash
python main.py
```

## Usage
1. Open the local app in your browser.
2. Upload a PDF and wait for processing to finish.
3. Ask questions about the document in the chat panel.

## Notes
- The ChromaDB persistence path is set to `./<CHROMA_FOLDER_NAME>/<CHROMA_DB_NAME>` in `rag_connector.py`. Update it if you want a different local path.
- The current pipeline uses simple fixed-size chunking and basic prompt construction.

## Troubleshooting
- If `/upload` returns an error, verify the file is a PDF.
- If responses are empty, check `OPENAI_API_KEY` and network access.
- If ngrok fails to start, confirm `NGROK_AUTH_TOKEN` is valid or remove ngrok setup.
