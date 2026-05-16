from fastapi import FastAPI, HTTPException, UploadFile, File, status, Query
from pydantic import BaseModel, Field
from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility
from sentence_transformers import SentenceTransformer
from typing import Optional
import ollama
import uvicorn
import pypdf
import io

app = FastAPI(
    title="Managed Multi-Tenant Local RAG Search Engine API",
    description="Local RAG gateway with dynamic file uploading and targeted deletion management.",
    version="5.0.0"
)

# ----------------------------------------------------
# 1. STRUCTURAL DATABASE SCHEMA INITIALIZATION
# ----------------------------------------------------
print("Connecting to Milvus vector cluster...")
connections.connect("default", host="standalone", port="19530")

COLLECTION_NAME = "wikipedia_search"

# Initialize or connect to the schema layout
if not utility.has_collection(COLLECTION_NAME):
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=384),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="filename", dtype=DataType.VARCHAR, max_length=500)
    ]
    schema = CollectionSchema(fields, description="Dynamic metadata-partitioned local RAG store.")
    collection = Collection(name=COLLECTION_NAME, schema=schema)
    index_params = {
        "metric_type": "L2",
        "index_type": "HNSW",
        "params": {"M": 8, "efConstruction": 64}
    }
    collection.create_index(field_name="vector", index_params=index_params)
else:
    collection = Collection(name=COLLECTION_NAME)

collection.load()

print("Loading Bi-Encoder model (all-MiniLM-L6-v2)...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
print("Fully-managed partitioned infrastructure completely active.")

# ----------------------------------------------------
# 2. DATA STRUCURED SCHEMAS
# ----------------------------------------------------
class RAGQuery(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)
    file_filter: Optional[str] = Field(default=None)

class RAGResponse(BaseModel):
    answer: str
    sources: list[str]

# ----------------------------------------------------
# 3. TEXT UTILITY CHUNKER
# ----------------------------------------------------
def chunk_text(text: str, chunk_size: int = 400, overlap: int = 40) -> list[str]:
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks

# ----------------------------------------------------
# 4. ROUTE DEFINITIONS
# ----------------------------------------------------
@app.get("/files")
def list_ingested_files():
    try:
        res = collection.query(expr="id >= 0", output_fields=["filename"], limit=1000)
        unique_files = sorted(list(set([row["filename"] for row in res if "filename" in row])))
        return {"files": unique_files}
    except Exception as e:
        return {"files": []}

@app.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...)):
    try:
        content = ""
        filename = file.filename

        if filename.lower().endswith(".txt"):
            raw_bytes = await file.read()
            content = raw_bytes.decode("utf-8", errors="ignore")
        elif filename.lower().endswith(".pdf"):
            raw_bytes = await file.read()
            pdf_reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
            content = " ".join([page.extract_text() for page in pdf_reader.pages if page.extract_text()])
        else:
            raise HTTPException(status_code=400, detail="Only .txt or .pdf files are supported.")

        if not content.strip():
            raise HTTPException(status_code=400, detail="The file has no extractable text data.")

        chunks = chunk_text(content)
        vectors = embed_model.encode(chunks).tolist()
        filenames = [filename] * len(chunks)
        
        data_to_insert = [vectors, chunks, filenames]
        collection.insert(data_to_insert)
        
        collection.flush()
        collection.load()

        return {"status": "success", "chunks_processed": len(chunks)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/delete", status_code=status.HTTP_200_OK)
def delete_document(filename: str = Query(..., description="The exact filename string to wipe from memory.")):
    """
    Executes a hard delete expression query inside Milvus to remove 
    all vector chunks tagged with this filename.
    """
    try:
        # Build the exact matching filter condition
        deletion_expr = f'filename == "{filename}"'
        print(f"Executing explicit database purge: {deletion_expr}")
        
        # Wipe records matching the file name tag
        collection.delete(expr=deletion_expr)
        
        # Flush the background disk segment files to sync the index changes
        collection.flush()
        collection.load()
        
        return {"status": "success", "message": f"Successfully wiped document '{filename}' from vector store."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database deletion failure occurred: {str(e)}")

@app.post("/ask", response_model=RAGResponse)
def local_rag_query(payload: RAGQuery):
    try:
        query_vector = embed_model.encode(payload.question).tolist()
        search_params = {"metric_type": "L2", "params": {"ef": 64}}
        
        expr_filter = None
        if payload.file_filter and payload.file_filter != "All Documents":
            expr_filter = f'filename == "{payload.file_filter}"'

        raw_results = collection.search(
            data=[query_vector],
            anns_field="vector",
            param=search_params,
            limit=payload.top_k,
            expr=expr_filter,
            output_fields=["text", "filename"]
        )
        
        context_chunks = []
        if raw_results:
            for hit in raw_results[0]:
                text_snippet = hit.entity.get("text")
                if text_snippet:
                    context_chunks.append(text_snippet)
                    
        if not context_chunks:
            return RAGResponse(
                answer="I could not find any matching text inside the selected document index scope.",
                sources=[]
            )
            
        context_str = "\n\n".join([f"[Source]: {text}" for text in context_chunks])
        
        system_prompt = (
            "You are a precise, analytical academic research assistant. Your goal is to answer the user's question "
            "truthfully using ONLY the provided verified context segments below. Be highly factual and objective.\n"
            "CRITICAL DIRECTIVE: If the answer cannot be confidently derived from the provided context segments, "
            "say exactly: 'I am sorry, but the provided database context does not contain enough information to answer that question.' "
            "Do not use outside knowledge or hallucinate background data."
        )
        
        user_prompt = f"--- VERIFIED CONTEXT START ---\n{context_str}\n--- VERIFIED CONTEXT END ---\n\nUser Question: {payload.question}"
        
        ollama_client = ollama.Client(host="http://host.docker.internal:11434")
        response = ollama_client.chat(
            model="llama3.2:3b",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            options={"temperature": 0.2}
        )
        
        return RAGResponse(answer=response["message"]["content"], sources=context_chunks)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)