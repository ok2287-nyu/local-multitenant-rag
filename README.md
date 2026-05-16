# Local Multi-Tenant RAG Engine 🤖

A completely private, air-gapped, zero-cost Retrieval-Augmented Generation (RAG) assistant built using a decoupled microservice architecture. This system allows users to isolate, search, and manage personal data repositories seamlessly using vector metadata filtering to completely eliminate cross-document context pollution.

## 🏗️ Architecture Stack
- **Frontend Tier:** Streamlit web application dashboard interface providing dynamic CRUD lifecycle controls.
- **Backend Tier:** FastAPI ASGI gateway hosting text chunking utilities and embedding generation pipelines.
- **Vector Database Cluster:** Milvus (high-performance vector indexing engine), paired with etcd (distributed metadata synchronization) and MinIO (object storage handling).
- **Inference Engine:** Native Ollama client serving `llama3.2:3b` running on the host machine to leverage raw hardware graphics acceleration (GPU).
- **Embedding Model:** `all-MiniLM-L6-v2` (384-dimensional space) pre-cached straight into the backend image layer.

## 🛠️ Key Features
- **Boolean Metadata Index Filtering:** Bypasses unpartitioned global graph traversals to cleanly isolate searches to specific documents, completely mitigating cross-document context pollution.
- **Dynamic CRUD Lifecycle Management:** An interactive sidebar control suite allowing on-the-fly binary document ingestion (.pdf, .txt) and full hard-purges of specific document vector spaces.
- **Optimized Pre-Cached Build Layer:** Embedding model weights are baked directly into the Docker image layers during the build phase, ensuring instant container startup, deterministic state, and 100% offline functionality.

## 🚀 One-Command Quick Start

### Prerequisites
1. Ensure you have **Docker Desktop** installed and running on your system.
2. Ensure you have **Ollama** running locally on your host system with the model pulled:
   `ollama pull llama3.2:3b`

### Installation & Deployment
1. Clone this repository and navigate to the project root:
   `git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git`
   `cd semantic-search-engine`

2. Power up the entire multi-tier stack with a single command:
   `docker compose up --build -d`
   *(Note: The initial compilation will download the required deep learning framework layers, but subsequent boots will leverage cached image layers and launch instantly in under 3 seconds).*

3. Open your default web browser and navigate to the live interface:
   `http://localhost:8501`

## 📂 Project Structure
- **src/app.py:** FastAPI Backend API & Milvus Integration Layer
- **src/ui.py:** Streamlit Frontend User Interface
- **backend.Dockerfile:** Optimized build blueprint for the API container
- **frontend.Dockerfile:** Build blueprint for the Web UI container
- **docker-compose.yml:** Master orchestration file linking the 5-tier network
- **.gitignore:** Excludes local virtual environments and heavy data volumes