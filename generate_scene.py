import httpx
import json
from pathlib import Path

prompt_text = Path("rendered_prompt.txt").read_text(encoding="utf-8")

payload = {
    "model": "chat",
    "messages": [
        {"role": "user", "content": "You are a creative writer mimicking the style specified in the prompt packet.\n\n" + prompt_text}
    ],
    "max_tokens": 4000,
    "temperature": 0.7
}

print("Calling LLM chat completions...")
response = httpx.post(
    "http://127.0.0.1:8002/v1/chat/completions",
    json=payload,
    headers={"Content-Type": "application/json"},
    timeout=240.0
)

data = response.json()
if "choices" in data and len(data["choices"]) > 0:
    msg = data["choices"][0]["message"]
    reasoning = msg.get("reasoning", "") or ""
    content = msg.get("content", "") or ""
    
    output = f"=== REASONING ===\n{reasoning}\n=== CONTENT ===\n{content}"
    Path("generated_scene.txt").write_text(output, encoding="utf-8")
    print("Success! Saved to generated_scene.txt.")
else:
    print("No choices.", json.dumps(data, indent=2))

