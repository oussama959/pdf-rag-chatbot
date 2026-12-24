import os
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=os.getenv("GROQ_API_KEY"))

QUESTION = "Explique le RAG en une phrase, en français."
for model in ["qwen/qwen3.8-27b", "openai/gpt-oss-20b", "openai/gpt-oss-120b"]:
    start = time.time()
    try:
        reply = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": QUESTION}], temperature=0)
        text = reply.choices[0].message.content or ""
        print(f"=== {model}  ({time.time() - start:.1f} s, {reply.usage.total_tokens} tokens)")
        print(text[:400], "\n")
    except Exception as e:          # modèle retiré (404), limite atteinte (429)...
        print(f"=== {model} : ERREUR {e}\n")