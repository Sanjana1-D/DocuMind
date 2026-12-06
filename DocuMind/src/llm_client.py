import ollama
import os
from typing import List, Dict, Any
from dotenv import load_dotenv
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

class LLMClient:
    """
    Interface for interacting with the local Ollama server.
    Supports conversation context and error handling.
    """
    def __init__(self, model: str = None):
        self.model = model or os.getenv("OLLAMA_MODEL", "gemma4:12b")
        logger.info(f"Initialized LLMClient with model: {self.model}")

    def generate_response(self, prompt: str, context: List[Dict[str, str]] = None) -> str:
        """
        Sends a prompt to the LLM with optional conversation context.

        :param prompt: The user's query.
        :param context: A list of dictionaries containing {'role': 'user'|'assistant', 'content': '...'}
        :return: The generated response.
        """
        messages = []
        if context:
            for msg in context:
                messages.append({'role': msg['role'], 'content': msg['content']})

        messages.append({'role': 'user', 'content': prompt})

        try:
            response = ollama.chat(
                model=self.model,
                messages=messages,
                options={"num_predict": 1024, "temperature": 0.7}
            )
            return response['message']['content']
        except Exception as e:
            logger.error(f"Error connecting to Ollama: {e}")
            return f"Error: Unable to connect to Ollama. Please ensure the Ollama server is running and the model '{self.model}' is pulled."

    def get_context_window(self, context: List[Dict[str, str]], max_turns: int = 5) -> List[Dict[str, str]]:
        """
        Returns the latest 'n' turns of conversation to maintain context without overflowing.
        """
        return context[-max_turns:] if context else []
