
import os
import numpy as np
from transformers import BlipProcessor, BlipForConditionalGeneration, CLIPProcessor, CLIPModel
import torch
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
from geopy.geocoders import Nominatim
from keybert import KeyBERT
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
import uuid

# Initialize models
device = "cuda" if torch.cuda.is_available() else "cpu"

model_clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor_clip = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

processor_blip = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model_blip = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

kw_model = KeyBERT(model='all-MiniLM-L6-v2')
geolocator = Nominatim(user_agent="memory_app")

# Functions (keep all your existing functions)
def image_to_embedding(img):
    inputs = processor_clip(images=img, return_tensors="pt").to(device)
    with torch.no_grad():
        emb = model_clip.get_image_features(**inputs)
    emb = emb / emb.norm(dim=-1, keepdim=True)  
    return emb.squeeze(0).cpu().numpy()

def text_to_embedding(text):
    inputs = processor_clip(text=[text], return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        emb = model_clip.get_text_features(**inputs)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.squeeze(0).cpu().numpy()

def combine_embeddings(image_emb, text_emb, alpha=0.5):
    combined = alpha * image_emb + (1 - alpha) * text_emb
    combined = combined / np.linalg.norm(combined)
    return combined

def extract_exif_data(image_path):
    image = Image.open(image_path)
    exif_data = image._getexif()
    exif = {}
    if exif_data:
        for tag_id, value in exif_data.items():
            tag = TAGS.get(tag_id, tag_id)
            if tag == "GPSInfo":
                gps_data = {}
                for gps_id, gps_val in value.items():
                    gps_tag = GPSTAGS.get(gps_id, gps_id)
                    gps_data[gps_tag] = gps_val
                exif[tag] = gps_data
            else:
                exif[tag] = value
    return exif

def convert_to_degrees(value):
    d = float(value[0][0]) / float(value[0][1])
    m = float(value[1][0]) / float(value[1][1])
    s = float(value[2][0]) / float(value[2][1])
    return d + (m / 60.0) + (s / 3600.0)

def get_lat_lon(exif_data):
    lat = None
    lon = None
    if "GPSInfo" in exif_data:
        gps_info = exif_data["GPSInfo"]
        gps_latitude = gps_info.get("GPSLatitude")
        gps_latitude_ref = gps_info.get("GPSLatitudeRef")
        gps_longitude = gps_info.get("GPSLongitude")
        gps_longitude_ref = gps_info.get("GPSLongitudeRef")
        if gps_latitude and gps_latitude_ref and gps_longitude and gps_longitude_ref:
            lat = convert_to_degrees(gps_latitude)
            if gps_latitude_ref != "N":
                lat = -lat
            lon = convert_to_degrees(gps_longitude)
            if gps_longitude_ref != "E":
                lon = -lon
    return lat, lon

def get_location_name(lat, lon):
    try:
        location = geolocator.reverse((lat, lon), exactly_one=True)
        return location.address if location else "Unknown Location"
    except:
        return "Unknown Location"

def processing_images(image_path):
    exif_data = extract_exif_data(image_path)
    lat, lon = get_lat_lon(exif_data)
    img = Image.open(image_path).convert("RGB")
    
    with torch.no_grad():
        inputs = processor_blip(images=img, return_tensors="pt")
        outputs = model_blip.generate(**inputs, max_length=40)
    
    caption_text = processor_blip.decode(outputs[0], skip_special_tokens=True)
    location = None
    if lat is not None and lon is not None:
        location = get_location_name(lat, lon)
    
    keywords = kw_model.extract_keywords(caption_text, keyphrase_ngram_range=(1, 2), stop_words='english', top_n=5)
    embedding = combine_embeddings(image_to_embedding(img), text_to_embedding(caption_text))
    
    return {
        "image_path": image_path,
        "caption": caption_text,
        "keywords": keywords,
        "date_taken": exif_data.get("DateTimeOriginal"),
        "camera_make": exif_data.get("Make"),
        "camera_model": exif_data.get("Model"),
        "latitude": lat,
        "longitude": lon,
        "location": location,
        "embedding": embedding
    }

def process_and_index_images(folder="downloaded_images"):
    """Process images and index them in Qdrant"""
    # Get all images
    images = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".jpg")]
    
    # Process images
    result = []
    for img_path in images:
        print(f"Processing: {img_path}")
        data = processing_images(img_path)
        result.append(data)
    
    # Initialize Qdrant client
    client = QdrantClient(url="http://localhost:6333")
    COLLECTION_NAME = "memories"
    
    # Delete existing collection if it exists
    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"Deleted existing collection: {COLLECTION_NAME}")
    except Exception as e:
        print(f"No existing collection to delete: {e}")
    
    # Create new collection with 512 dimensions (for CLIP)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=512,
            distance=Distance.COSINE
        )
    )
    
    # Prepare points for upsert
    points = []
    for item in result:
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, item["image_path"]))
        
        # Convert embedding to list if it's numpy array
        embedding = item["embedding"]
        if hasattr(embedding, 'tolist'):
            embedding = embedding.tolist()
        
        points.append(
            PointStruct(
                id=point_id,
                vector=embedding,
                payload={
                    "image_path": item["image_path"],
                    "caption": item["caption"],
                    "keywords": [k[0] for k in item["keywords"]],
                    "location": item["location"],
                    "date_taken": item["date_taken"],
                    "camera_make": item["camera_make"],
                    "camera_model": item["camera_model"]
                }
            )
        )
    
    # Upsert in batches
    batch_size = 100
    for i in range(0, len(points), batch_size):
        batch = points[i:i + batch_size]
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=batch
        )
        print(f"Upserted batch {i//batch_size + 1}")
    
    print(f"Total points upserted: {len(points)}")
    
    # Display results
    for r in result:
        print(f"\nImage: {r['image_path']}")
        print(f"Caption: {r['caption']}")
        print(f"Keywords: {r['keywords']}")
        print(f"Location: {r['location']}")
    
    return result

if __name__ == "__main__":
    # Run the processing and indexing
    result = process_and_index_images("downloaded_images")