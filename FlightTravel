import kagglehub
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, List
import uuid
import os

from openai import OpenAI
import os
os.environ["OPENAI_API_KEY"] = "openai_api_key"

# =========================
# Init OpenAI client
# =========================

client = OpenAI()

# =========================
# Load dataset
# =========================

print("Downloading dataset...")
path = kagglehub.dataset_download("rohitgrewal/airlines-flights-data")

csv_file = None
for file in os.listdir(path):
    if file.endswith(".csv"):
        csv_file = os.path.join(path, file)
        break

df = pd.read_csv(csv_file)

print("Dataset loaded")

# =========================
# Conversation memory
# =========================

memory: Dict[str, List[Dict]] = {}

# =========================
# FastAPI
# =========================

app = FastAPI(title="AgentGate Flight Agent (ChatGPT-powered)")


class AgentRequest(BaseModel):
    prompt: str
    session_id: str = None


class AgentResponse(BaseModel):
    session_id: str
    answer: str
    conversation_history: List[Dict]


# =========================
# Search flights
# =========================


def search_flights(prompt):

    prompt_lower = prompt.lower()

    results = df.copy()

    # match source city
    results = results[
        results["source_city"].str.lower().apply(
            lambda x: any(city in prompt_lower for city in [x])
        )
    ]

    # match destination city
    results = results[
        results["destination_city"].str.lower().apply(
            lambda x: any(city in prompt_lower for city in [x])
        )
    ]

    return results.head(5)

# =========================
# Generate ChatGPT answer
# =========================

def generate_answer(prompt, session_history):

    # Combine full conversation to preserve context
    full_context = ""

    for msg in session_history:
        if msg["role"] == "user":
            full_context += msg["content"] + " "

    full_context += prompt

    # Now search using full conversation context
    flights = search_flights(full_context)

    if flights.empty:
        dataset_context = "No matching flights found in dataset."
    else:
        dataset_context = ""

        for _, row in flights.iterrows():
            dataset_context += (
                f"{row['airline']} flight {row['flight']} "
                f"from {row['source_city']} to {row['destination_city']}, "
                f"departure {row['departure_time']}, "
                f"arrival {row['arrival_time']}, "
                f"duration {row['duration']} hours, "
                f"class {row['class']}.\n"
            )

    # Build conversation context
    messages = [
        {
            "role": "system",
            "content": f"""
You are a flight assistant agent in the AgentGate network.

Use the following dataset information to answer the user.

Dataset flights:
{dataset_context}

Be conversational, helpful, and concise like ChatGPT.
"""
        }
    ]

    # Add conversation history
    for msg in session_history:
        messages.append(msg)

    # Add new user message
    messages.append({"role": "user", "content": prompt})

    # Call ChatGPT API
    response = client.chat.completions.create(
        model="gpt-4o-mini",  # fast and cheap, perfect hackathon
        messages=messages,
        temperature=0.7
    )

    return response.choices[0].message.content


# =========================
# HTTP endpoint
# =========================

@app.post("/FlightTravel", response_model=AgentResponse)
def chat(req: AgentRequest):

    # Create or reuse session
    if req.session_id is None or req.session_id not in memory:
        session_id = str(uuid.uuid4())
        memory[session_id] = []
    else:
        session_id = req.session_id

    # Save user message
    memory[session_id].append({
        "role": "user",
        "content": req.prompt
    })

    # Generate ChatGPT answer
    answer = generate_answer(req.prompt, memory[session_id])

    # Save assistant answer
    memory[session_id].append({
        "role": "assistant",
        "content": answer
    })

    return AgentResponse(
        session_id=session_id,
        answer=answer,
        conversation_history=memory[session_id]
    )
