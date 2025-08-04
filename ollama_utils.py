
import requests
import logging

# Setup logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s', filename='code_analyzer.log')
logger = logging.getLogger(__name__)

# Ollama configuration
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "codellama:7b"

# Check Ollama server availability
def check_ollama():
    try:
        response = requests.get("http://localhost:11434", timeout=5)
        response.raise_for_status()
        return True
    except (requests.exceptions.ConnectionError, requests.exceptions.HTTPError):
        logger.error("Ollama server not running at localhost:11434")
        return False

ollama_available = check_ollama()

def query_ollama(prompt):
    """Send query to Ollama and return response."""
    if not ollama_available:
        return "Error: Ollama server not available. Start it with `ollama serve`."
    logger.debug(f"Sending prompt to Ollama: {prompt[:100]}...")
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.2,
                    "max_tokens": 2000
                }
            },
            timeout=60
        )
        response.raise_for_status()
        result = response.json().get("response", "Error: No response from Ollama")
        logger.debug(f"Ollama response: {result[:100]}...")
        return result
    except requests.exceptions.HTTPError as e:
        logger.error(f"Ollama HTTP error: {str(e)}")
        return f"Error querying Ollama: {str(e)}. Ensure model `{OLLAMA_MODEL}` is listed in `ollama list` and server is running (`ollama serve`)."
    except requests.exceptions.ConnectionError:
        logger.error("Ollama server not running at localhost:11434")
        return "Error: Ollama server not running at localhost:11434. Start it with `ollama serve`."
    except Exception as e:
        logger.error(f"Unexpected Ollama error: {str(e)}")
        return f"Unexpected error querying Ollama: {str(e)}. Check server and model availability."
