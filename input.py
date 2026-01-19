
import torch
from transformers import CLIPProcessor, CLIPModel
from qdrant_client.http.models import Filter, FieldCondition, MatchAny
from qdrant_client import QdrantClient
from keybert import KeyBERT

device = "cuda" if torch.cuda.is_available() else "cpu"
model_clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor_clip = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
kw_model = KeyBERT(model='all-MiniLM-L6-v2')

# Initialize Qdrant client
client = QdrantClient(url="http://localhost:6333")
COLLECTION_NAME = "memories"

def text_to_embedding_clip(text):
    """Convert text to CLIP embedding (512 dimensions)"""
    inputs = processor_clip(text=[text], return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        emb = model_clip.get_text_features(**inputs)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.squeeze(0).cpu().numpy()

def search_memories(query_text, top_n=5):
    """Search for memories based on query text"""
    # Extract keywords
    keywords = kw_model.extract_keywords(
        query_text,
        keyphrase_ngram_range=(1, 2),
        stop_words="english",
        top_n=5
    )
    keyword_list = [kw[0] for kw in keywords]
    
    # Create filter
    payload_filter = Filter(
        must=[
            FieldCondition(
                key="keywords",
                match=MatchAny(any=keyword_list)
            )
        ]
    )
    
    # Create embedding with CLIP
    query_vector = text_to_embedding_clip(query_text).tolist()
    print(f"Query vector dimension: {len(query_vector)}")  # Should be 512
    
    # Query the collection
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=payload_filter,
        limit=top_n
    ).points
    
    return results

if __name__ == "__main__":
    
    input_text = "A beautiful sunset over the mountains"
    
    results = search_memories(input_text, top_n=5)
    
    if not results:
        print("No results found.")
    else:
        for i, hit in enumerate(results):
            payload = hit.payload
            print(f"\n--- Result {i+1} ---")
            print(f"Score: {round(hit.score, 4)}")
            print(f"Image Path: {payload.get('image_path')}")
            print(f"Caption: {payload.get('caption')}")
            print(f"Keywords: {payload.get('keywords')}")
            if payload.get('location'):
                print(f"Location: {payload.get('location')}")