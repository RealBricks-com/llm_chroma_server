from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
import chromadb
import mysql.connector
import requests
import os
from typing import List
import json
from decimal import Decimal

app = FastAPI()

# Define Pydantic request model
class QueryRequest(BaseModel):
    query: str

# =============================
# Ollama functions
# =============================
def get_embedding(text: str):
    print(f"[Embedding] Getting embedding for: {text}")
    r = requests.post(
        "http://localhost:11434/api/embeddings",
        json={"model": "nomic-embed-text", "prompt": text}
    )
    try:
        data = r.json()
    except Exception:
        print(f"[Embedding Error] Invalid JSON from Ollama: {r.text}")
        return None

    embedding = data.get("embedding")
    if embedding is None:
        print(f"[Embedding Error] No embedding found: {data}")
    return embedding

def ask_llm_with_context(user_query: str, context: str) -> str:
    print(f"[LLM] Asking LLM with context length {len(context)}")
    prompt = f"""
You are a helpful assistant with access to real estate project information.
Use the following context to answer the user's question in a concise way.

CONTEXT:
{context}

USER QUESTION:
{user_query}

Answer in a friendly and clear way. If the context is not enough, say so.
    """
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "phi3:3.8b",
            "prompt": prompt,
            "stream": False
        }
    )
    try:
        data = r.json()
    except Exception:
        print(f"[LLM Error] Invalid JSON from Ollama: {r.text}")
        return "[Error] LLM returned invalid JSON."

    if "response" in data:
        return data["response"]
    else:
        print(f"[LLM Error] Unexpected Ollama output: {data}")
        return "[Error] LLM returned unexpected format."

# =============================
# Connect to ChromaDB
# =============================
PERSIST_DIR = "./chroma_store"
os.makedirs(PERSIST_DIR, exist_ok=True)
chroma_client = chromadb.PersistentClient(path=PERSIST_DIR)

collection_name = "projects_collection"
try:
    collection = chroma_client.get_collection(name=collection_name)
    print(f"[Chroma] Loaded collection: {collection_name}")
except Exception:
    collection = chroma_client.create_collection(name=collection_name)
    print(f"[Chroma] Created new collection: {collection_name}")

# =============================
# Connect to MySQL
# =============================
print("[MySQL] Connecting to database...")
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="root",
    database="real_estate_mvp_updated"
)
print("[MySQL] Connected successfully.")

# =============================
# Load MySQL data into ChromaDB
# =============================
@app.get("/load_data")
def load_data():
    print("[Load Data] Loading data from MySQL view vw_project_details...")
    cursor = db.cursor(dictionary=True)
    cursor.execute("""
        SELECT project_id, rera_id, project_name, description, property_type, 
               carpet_area_sqft, min_price, status, developer_name, area_name, 
               sub_district_name, district_name, city_name, state_name, 
               amenities, legal_documents, unit_types, total_units_available, 
               max_floors, nearby_locations 
        FROM vw_project_details
    """)
    rows = cursor.fetchall()

    if not rows:
        return {"message": "No data found in MySQL view vw_project_details"}

    for row in rows:
        text = f"{row['project_name']} {row['description']} Property Type: {row['property_type']} "
        text += f"Location: {row['area_name']}, {row['sub_district_name']}, {row['district_name']}, "
        text += f"{row['city_name']}, {row['state_name']} "
        text += f"Amenities: {row['amenities']} Legal Documents: {row['legal_documents']} "
        text += f"Unit Types: {row['unit_types']} Total Units: {row['total_units_available']} "
        text += f"Max Floors: {row['max_floors']} Nearby Locations: {row['nearby_locations']}"
        embedding = get_embedding(text)
        if embedding:
            collection.add(
                ids=[str(row["project_id"])],
                documents=[text],
                metadatas=[{
                    "project_name": row["project_name"],
                    "rera_id": row["rera_id"],
                    "description": row["description"] or "",
                    "property_type": row["property_type"],
                    "carpet_area_sqft": int(row["carpet_area_sqft"] or 0),
                    "min_price": float(row["min_price"]) if isinstance(row["min_price"], Decimal) else row["min_price"],
                    "status": row["status"],
                    "developer_name": row["developer_name"],
                    "area_name": row["area_name"],
                    "sub_district_name": row["sub_district_name"],
                    "district_name": row["district_name"],
                    "city_name": row["city_name"],
                    "state_name": row["state_name"],
                    "amenities": row["amenities"] or "",
                    "legal_documents": row["legal_documents"] or "",
                    "unit_types": row["unit_types"] or "",
                    "total_units_available": int(row["total_units_available"] or 0) if isinstance(row["total_units_available"], Decimal) else row["total_units_available"] or 0,
                    "max_floors": int(row["max_floors"] or 0),
                    "nearby_locations": row["nearby_locations"] or ""
                }],
                embeddings=[embedding]
            )
            print(f"[Load Data] Inserted project {row['project_id']} into ChromaDB")

    return {"message": f"Inserted {len(rows)} records into ChromaDB"}

# =============================
# Root endpoint
# =============================
@app.get("/")
def home():
    return {"message": "it's working"}

# =============================
# Search endpoint
# =============================
@app.post("/search")
def search_cars(request: QueryRequest):
    embedding = get_embedding(request.query)

    if not embedding:
        return {"results": [], "message": "Failed to get embedding"}

    results = collection.query(
        query_embeddings=[embedding],
        n_results=3
    )

    ids = results["ids"][0]

    if not ids:
        return {"results": []}

    # Convert string IDs to ints
    int_ids = [int(i) for i in ids]

    return int_ids

# =============================
# WebSocket Chat Manager
# =============================
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        print(f"[WebSocket] Client connected. Active connections: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
        print(f"[WebSocket] Client disconnected. Active connections: {len(self.active_connections)}")

    async def send_message(self, message: str, websocket: WebSocket, role="assistant"):
        print(f"[WebSocket] Sending message: {message[:50]}...")
        payload = {"role": role, "content": message}
        await websocket.send_text(json.dumps(payload))

manager = ConnectionManager()

@app.websocket("/ws/chat")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            user_input = await websocket.receive_text()
            print(f"[WebSocket] Received input: {user_input}")

            # Parse JSON input and extract the message
            try:
                user_data = json.loads(user_input)
                user_query = user_data.get("message", user_input)  # Fallback to raw input if no message field
            except json.JSONDecodeError:
                print(f"[WebSocket] Invalid JSON input: {user_input}")
                user_query = user_input  # Use raw input if JSON parsing fails

            # Send user message to the client
            await manager.send_message(user_query, websocket, role="user")

            embedding = get_embedding(user_query)
            if not embedding:
                await manager.send_message("[Error] Failed to get embedding.", websocket)
                continue

            results = collection.query(query_embeddings=[embedding], n_results=3)
            ids = results["ids"][0]
            context_texts = []

            if ids:
                cursor = db.cursor(dictionary=True)
                format_ids = ",".join([str(id) for id in ids])  # Ensure IDs are strings
                try:
                    cursor.execute(f"""
                        SELECT project_id, rera_id, project_name, description, property_type, 
                               carpet_area_sqft, min_price, status, developer_name, 
                               area_name, sub_district_name, district_name, city_name, 
                               state_name, amenities, legal_documents, unit_types, 
                               total_units_available, max_floors, nearby_locations 
                        FROM vw_project_details 
                        WHERE project_id IN ({format_ids})
                    """)
                    rows = cursor.fetchall()
                    print(f"[WebSocket] Retrieved {len(rows)} rows for IDs: {format_ids}")
                    for row in rows:
                        print(f"[WebSocket] Processing row: {row}")
                        context_text = f"Project: {row.get('project_name', 'Unknown')} (RERA ID: {row.get('rera_id', 'N/A')})\n"
                        context_text += f"Description: {row.get('description', 'No description available')}\n"
                        context_text += f"Property Type: {row.get('property_type', 'N/A')}\n"
                        context_text += f"Carpet Area: {row.get('carpet_area_sqft', 0)} sqft\n"
                        context_text += f"Min Price: {row.get('min_price', 0)}\n"
                        context_text += f"Status: {row.get('status', 'N/A')}\n"
                        context_text += f"Developer: {row.get('developer_name', 'Unknown')}\n"
                        context_text += f"Location: {row.get('area_name', 'N/A')}, {row.get('sub_district_name', 'N/A')}, "
                        context_text += f"{row.get('district_name', 'N/A')}, {row.get('city_name', 'N/A')}, {row.get('state_name', 'N/A')}\n"
                        context_text += f"Amenities: {row.get('amenities', 'None')}\n"
                        context_text += f"Legal Documents: {row.get('legal_documents', 'None')}\n"
                        context_text += f"Unit Types: {row.get('unit_types', 'None')}\n"
                        context_text += f"Total Units Available: {row.get('total_units_available', 0)}\n"
                        context_text += f"Max Floors: {row.get('max_floors', 0)}\n"
                        context_text += f"Nearby Locations: {row.get('nearby_locations', 'None')}"
                        context_texts.append(context_text)
                except mysql.connector.Error as e:
                    print(f"[WebSocket] MySQL query error: {e}")
                    await manager.send_message(f"[Error] Database query failed: {str(e)}", websocket)
                    continue
            else:
                context_texts.append("No relevant data found.")

            context_str = "\n\n".join(context_texts)
            answer = ask_llm_with_context(user_query, context_str)

            await manager.send_message(answer, websocket, role="assistant")

    except WebSocketDisconnect:
        manager.disconnect(websocket)