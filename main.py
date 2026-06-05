import os
import shutil
from typing import List
import time
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
import pytesseract
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEmbeddings, ChatHuggingFace
from langchain_experimental.text_splitter import SemanticChunker

from supabase.client import Client, create_client
from langchain_community.vectorstores import SupabaseVectorStore

from langchain_community.document_loaders import (
    PyMuPDFLoader, 
    Docx2txtLoader, 
    TextLoader, 
    UnstructuredMarkdownLoader
)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

load_dotenv()
app = FastAPI(title="Production Free RAG API with Hugging Face")

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200", "http://127.0.0.1:4200"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"] 
)

SUPPORTED_LOADERS = {
    ".pdf": PyMuPDFLoader,
    ".docx": Docx2txtLoader,
    ".txt": TextLoader,
    ".md": UnstructuredMarkdownLoader
}

IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg"]

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

base_llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
    task="conversational",
    max_new_tokens=512,
    temperature=0.1,
    huggingfacehub_api_token=os.getenv("HF_TOKEN")
)

llm = ChatHuggingFace(llm=base_llm)

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    print("WARNING: Supabase credentials missing from the environment variables.")

supabase_client: Client = create_client(SUPABASE_URL, SUPABASE_KEY) if (SUPABASE_URL and SUPABASE_KEY) else None

vectorstore = SupabaseVectorStore(
    client=supabase_client,
    embedding=embeddings,
    table_name="documents",
    query_name="match_documents"
)

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):

    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in SUPPORTED_LOADERS and file_ext not in IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported format. Allowed: PDF, DOCX, TXT, MD, PNG, JPG, JPEG"
        )
    
    temp_path = f"temp_{file.filename}"
    try:
        with open(temp_path, "wb") as f:
            f.write(await file.read())

        documents = []

        if file_ext in IMAGE_EXTENSIONS:
            print(f"Extracting text from images via OCR: {file.filename}")
            image = Image.open(temp_path)
            extracted_text = pytesseract.image_to_string(image)

            if not extracted_text.strip():
                raise HTTPException(status_code=400, detail="OCR could not extract any readable text from this image")
            
            documents = [Document(page_content=extracted_text, metadata={"source": file.filename})]


        else:
            loader_class = SUPPORTED_LOADERS[file_ext]
            loader = loader_class(temp_path)
            documents = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size = 2000,
            chunk_overlap = 200
        )
        chunks=text_splitter.split_documents(documents)

        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i
            chunk.metadata["source"] = file.filename

        vectorstore.add_documents(chunks)

        return {
            "status": "success",
            "filename": file.filename,
            "chunks_created": len(chunks),
            "message": "Data processed and written securely to Supabase Cloud Storage!"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

class QuestionRequest(BaseModel):
    question: str
    filename: str

@app.post("/ask")
async def ask_question(request: QuestionRequest):
    try:
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": 7,
                "filter":{"source": request.filename} 

            }
        )

        template = """You are a precise assistant. Answer the question strictly using the provided context.
If you do not know the answer based on the context, say "I cannot find this information".

Context:
{context}

Question: {question}

Answer:"""
        prompt = ChatPromptTemplate.from_template(template)

        def format_docs(docs):
            if not docs:
                return ""
            return "\n\n".join(f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}" for d in docs)

        # Build a clean chain that expects a plain dictionary with "context" and "question"
        rag_chain = prompt | llm | StrOutputParser()

        print(f"🔍 Searching Supabase for question: {request.question}")
        
        # 1. Fetch relevant documents manually using the retriever
        docs = retriever.invoke(request.question)

        print(f"📄 RETRIEVED CHUNKS: {[d.page_content for d in docs]}")
        
        # 2. Format those documents into your context string
        context_string = format_docs(docs)
        
        # 3. Pass a standard Python dictionary straight into the chain invoke
        # This keeps Pydantic completely out of LangChain's internal classes!
        answer = rag_chain.invoke({
            "context": context_string,
            "question": request.question
        })
        
        return {"answer": answer, "status": "success"}

    except Exception as e:
        print(f"❌ ERROR inside /ask endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))