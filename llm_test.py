
import requests

# Ollama API endpoint

url = "http://localhost:11434/api/generate"

# Prepare the request

payload = {
    "model": "qwen2.5:1.5b",
    "prompt": "Explain revenue and profit in two sentences.",
    "stream": False
}

# Send HTTP POST request

response = requests.post(
    url,
    json=payload,
    timeout=120
)

# Check for HTTP errors

response.raise_for_status()

# Convert JSON response into Python dictionary

result = response.json()

# Display results

print("Status code:", response.status_code)
print("Model:", result["model"])
print("Generated answer:", result["response"])
