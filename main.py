import uvicorn
from fastapi import FastAPI, Request, File, UploadFile, Body, HTTPException
from fastapi.templating import Jinja2Templates
from fastapi.responses import JSONResponse
from pyngrok import ngrok
import shutil
import os
from rag_connector import process_the_file, get_the_vectors_from_chromadb, get_the_result_from_llm
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()
NGROK_AUTH_TOKEN = os.getenv("NGROK_AUTH_TOKEN")
ngrok.set_auth_token(NGROK_AUTH_TOKEN)
templates = Jinja2Templates(directory="templates")

current_path = ""  # ⚠️ See note below about this
UPLOAD_DIR = "uploads"

@app.get("/")
async def main_page(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/upload")
async def handle_upload(request: Request, file: UploadFile = File(...)):
    global current_path  # ✅ FIX 1: Declare global so assignment persists

    if not file.filename.endswith(".pdf"):
        return JSONResponse(
            status_code=400,
            content={"status": "error", "message": "Only PDF files are allowed."}
        )

    os.makedirs(UPLOAD_DIR, exist_ok=True)  # ✅ FIX 2: Ensure upload dir exists
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        current_path = file_path  # Now actually updates the global

        if process_the_file(file_path):
            return {"status": "success", "message": "Uploaded and processed successfully.", "filename": file.filename}
        else:
            return {"status": "error", "message": "Uploaded but processing failed.", "filename": file.filename}

    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})


@app.post("/chat")
async def chat(data: dict = Body(...)):
    user_text = data.get("message", "")

    # ✅ FIX 3: Was using `request.message` (wrong object) — use `user_text` instead
    if not user_text or not user_text.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    # ✅ FIX 4: Pass user_text to the query, not current_path
    documents = get_the_vectors_from_chromadb(user_text)
    bot_response = get_the_result_from_llm(user_text, documents)

    return {"response": bot_response}


try:
    public_url = ngrok.connect(4444)
    print(f"\n🚀 PUBLIC URL: {public_url}")
except Exception as e:
    print(f"Error connecting ngrok: {e}")

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=4444, reload=True)