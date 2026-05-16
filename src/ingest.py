import time
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from pymilvus import connections, utility, FieldSchema, CollectionSchema, DataType, Collection

def setup_milvus_collection(dim=384):
    print("Step 3: Connecting to Milvus standalone server inside Docker...")
    # Connects to the ports we opened in docker-compose.yml
    connections.connect("default", host="localhost", port="19530")
    
    collection_name = "wikipedia_search"
    
    # If the collection already exists from a previous run, clear it out
    if utility.has_collection(collection_name):
        print(f"Collection '{collection_name}' already exists. Dropping it for a fresh start...")
        utility.drop_collection(collection_name)
        
    # Define our data fields (Schema Design)
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dim),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535) # Max length for long text chunks
    ]
    
    schema = CollectionSchema(fields, description="Wikipedia semantic search database")
    collection = Collection(name=collection_name, schema=schema)
    
    print(f"Successfully created collection: '{collection_name}'")
    return collection

def build_vector_index(collection):
    print("Step 5: Building the HNSW vector search index graph...")
    # Configure HNSW index parameters (Industry standard for fast ANN lookup)
    index_params = {
        "metric_type": "L2",       # Euclidean distance to measure closeness
        "index_type": "HNSW",     # Hierarchical Navigable Small World algorithm
        "params": {"M": 16, "efConstruction": 200} 
    }
    collection.create_index(field_name="vector", index_params=index_params)
    print("HNSW Index successfully built on 'vector' field.")

def load_and_ingest_data():
    # 1. Initialize our external data stream and Bi-Encoder
    dataset = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    model = SentenceTransformer("all-MiniLM-L6-v2")
    
    # 2. Set up our database table architecture
    collection = setup_milvus_collection(dim=384)
    
    print("\nStep 4: Beginning batch data ingestion into Milvus...")
    
    # Preparation buckets for Batch Ingestion
    batch_vectors = []
    batch_texts = []
    batch_size = 50  # Industry standard: Process in chunks to save network round-trips
    
    article_limit = 10  # Let's upscale our test slightly to 10 full articles
    article_count = 0
    
    for article in dataset:
        if article_count >= article_limit:
            break
            
        title = article['title']
        text = article['text']
        chunks = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 100]
        
        print(f"Processing article: {title} ({len(chunks)} paragraphs)")
        
        for chunk in chunks:
            # Generate coordinate vector using Bi-Encoder
            vector = model.encode(chunk).tolist() # Convert numpy array to standard list for Milvus
            
            batch_vectors.append(vector)
            batch_texts.append(chunk)
            
            # When the batch is full, flush it over the network to Milvus
            if len(batch_vectors) == batch_size:
                data_to_insert = [batch_vectors, batch_texts]
                collection.insert(data_to_insert)
                # Reset batch containers
                batch_vectors = []
                batch_texts = []
                
        article_count += 1

    # Ingest any remainder data left in the final batch
    if batch_vectors:
        data_to_insert = [batch_vectors, batch_texts]
        collection.insert(data_to_insert)
        
    print(f"\nIngestion complete! Total entities in database: {collection.num_entities}")
    
    # 3. Build the fast structural search index map
    build_vector_index(collection)
    
    # 4. Load the collection into system memory so it's ready to handle queries instantly
    collection.load()
    print("Database collection loaded into memory. Ready for real-time querying!")

if __name__ == "__main__":
    load_and_ingest_data()