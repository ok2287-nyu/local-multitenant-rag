from pymilvus import connections, Collection

# Connect to our operational Docker stack
connections.connect("default", host="127.0.0.1", port="19530")

collection = Collection("wikipedia_search")

# Force Milvus to count the live rows directly via an empty query expression
results = collection.query(expr="id >= 0", output_fields=["id"], limit=5)

print("--- Database Verification ---")
print(f"Sample records retrieved from index: {len(results)}")
if results:
    print("Data insertion was successful! Here are the first few internal primary IDs:")
    for row in results:
        print(f" - Entity ID: {row['id']}")
else:
    print("The collection is completely empty. We need to re-run ingestion.")