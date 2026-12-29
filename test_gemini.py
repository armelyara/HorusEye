"""Minimal test: reach Gemini through Vertex AI on an emergency image."""
from google import genai
from google.genai import types

# Vertex AI mode (uses your GCP credits, not a pay-as-you-go API key)
client = genai.Client(
    vertexai=True,
    project="studio-6400668306-1ec3d",
    location="global",  # us-central1 returns 404 for this project
)

# Point to any local test image (an emergency scene if you have one)
with open("emergency.png", "rb") as f:
    image_bytes = f.read()

response = client.models.generate_content(
    model="gemini-3.5-flash",
    contents=[
        types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
        "Describe this scene. Is there an emergency? Answer briefly.",
    ],
)
print(response.text)
