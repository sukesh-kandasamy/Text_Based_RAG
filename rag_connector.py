import PyPDF2
import chromadb
from openai import OpenAI
import os
from dotenv import load_dotenv
from chromadb.utils import embedding_functions

load_dotenv()

# Openai config
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


CHROMA_DB_NAME = os.getenv("CHROMA_DB_NAME")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME")
CHROMA_FOLDER_NAME = os.getenv("CHROMA_FOLDER_NAME")


# Openai embeddings config
openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=OPENAI_API_KEY,
    model_name="text-embedding-3-small"
)

# Chromadb config
chroma_client = chromadb.PersistentClient(path=f"{CHROMA_FOLDER_NAME}/{CHROMA_DB_NAME}")
rag_collection = chroma_client.get_or_create_collection(name=f"{CHROMA_COLLECTION_NAME}", embedding_function=openai_ef)


# Openai client config
client = OpenAI(api_key=OPENAI_API_KEY)


def process_the_file(path):
    try:
        with open(path, 'rb') as pdf_file:
            reader = PyPDF2.PdfReader(pdf_file)
            total_pages = len(reader.pages)

            full_text = ""
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:  # ✅ FIX 1: Skip None pages (scanned/empty pages return None)
                    full_text += extracted

        # ✅ FIX 2: Guard against empty PDFs
        if not full_text.strip():
            print("Warning: No text extracted from PDF.")
            return False

        # ✅ FIX 3: Delete existing chunks for this file to avoid duplicate IDs on re-upload
        existing = rag_collection.get()
        if existing["ids"]:
            rag_collection.delete(ids=existing["ids"])

        # Chunking Logic (400 step, 500 window for overlap)
        chunks = []
        chunk_metadata = []

        for i in range(0, len(full_text), 400):
            chunk_text = full_text[i:i + 500]

            # ✅ FIX 4: Skip whitespace-only chunks (causes OpenAI embedding 400 error)
            if not chunk_text.strip():
                continue

            chunks.append(chunk_text)
            page_num = min((i // (len(full_text) // total_pages)) + 1, total_pages)
            chunk_metadata.append({"page": page_num, "start_char": i})

        chromadb_ids = [f"id_{i}" for i in range(len(chunks))]

        rag_collection.add(
            ids=chromadb_ids,
            documents=chunks,
            metadatas=chunk_metadata
        )

        return True

    except Exception as e:
        print(f"Error processing file: {e}")
        return False


def get_the_vectors_from_chromadb(query):
    # ✅ FIX 5: Guard against empty query (root cause of your original error)
    if not query or not query.strip():
        return []

    results = rag_collection.query(
        query_texts=[query],
        n_results=2
    )

    return results['documents'][0]


def get_the_result_from_llm(user_query, documents):
    model_name = "gpt-3.5-turbo"

    # ✅ FIX 6: Handle empty documents gracefully
    if not documents:
        return "I couldn't find any relevant context in the uploaded document to answer your question."

    messages = [
        {
            "role": "system",
            "content": "You are a helpful AI assistant named RAG bot. Help the user answer their query based on the context provided. If the user asks an out-of-context question, just say 'Please ask the question within the context'."
        },
        {
            "role": "user",
            "content": f"Context:\n{documents}\n\nUser Query: {user_query}"
        }
    ]

    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0
    )

    return response.choices[0].message.content