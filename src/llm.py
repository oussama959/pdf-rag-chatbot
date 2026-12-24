"""One place to talk to the LLM. Provider, model and key come from .env, so changing
provider (Groq, Ollama, OpenAI...) never requires touching the code."""
import os
import time

from dotenv import load_dotenv
from openai import NotFoundError, OpenAI, RateLimitError

load_dotenv()

client = OpenAI(base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
                api_key=os.getenv("LLM_API_KEY", "missing-key"))
MODELS = [m for m in (os.getenv("LLM_MODEL"), os.getenv("LLM_FALLBACK_MODEL")) if m]


class LLMUnavailable(Exception):
    """Raised when no model answered: the app shows a clean message instead of crashing."""


def chat(messages, temperature=0, retries=3):
    """Try the main model, wait and retry on 429 (rate limit), then switch to the fallback."""
    for model in MODELS:
        for attempt in range(retries):
            try:
                reply = client.chat.completions.create(model=model, messages=messages,
                                                       temperature=temperature)
                return reply.choices[0].message.content, model
            except RateLimitError:
                wait = 2 ** attempt                 # 1 s, 2 s, 4 s: exponential backoff
                print(f"   [llm] limite atteinte sur {model}, nouvel essai dans {wait} s")
                time.sleep(wait)
            except NotFoundError:
                print(f"   [llm] modèle {model} introuvable, on passe au suivant")
                break
    raise LLMUnavailable("Le service d'IA est momentanément saturé. Réessayez dans une minute.")


if __name__ == "__main__":
    text, model = chat([{"role": "user", "content": "Dis bonjour en une phrase."}])
    print(f"({model}) {text}")