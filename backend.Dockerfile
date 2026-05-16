# Use a lightweight official Python runtime base image
FROM python:3.11-slim

# Prevent Python from writing pyc files to disk and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Establish our working directory inside the container virtual file system
WORKDIR /app

# Install system utilities needed for building C++ dependencies if required
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements manifest and run pip installation inside the image layer
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the embedding model weights during the build phase so the container boots instantly
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy your actual application source code into the image workspace
COPY ./src /app/src

# Expose your FastAPI gateway port
EXPOSE 8000

# Fire up the production ASGI server loop
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]