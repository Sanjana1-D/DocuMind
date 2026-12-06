from typing import List, Dict, Any
from src.llm_client import LLMClient
from src.vector_store import VectorStore
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentTools:
    """
    Provides specific functionalities for processing documents.
    """
    def __init__(self, llm_client: LLMClient, vector_store: VectorStore):
        self.llm = llm_client
        self.vector_store = vector_store

    def summarize(self, chunks: List[Dict[str, Any]], detailed: bool = False) -> str:
        """
        Generates a summary of the provided document chunks.
        """
        if not chunks:
            return "No content available to summarize."
        combined_text = "\n".join([c['text'] for c in chunks])
        prompt = f"Summarize the following text in a { 'detailed' if detailed else 'short' } way:\n\n{combined_text}"
        return self.llm.generate_response(prompt)

    def extract_information(self, chunks: List[Dict[str, Any]]) -> str:
        """
        Extracts names, dates, figures, and key points.
        """
        if not chunks:
            return "No content available to extract from."
        combined_text = "\n".join([c['text'] for c in chunks])
        prompt = (
            f"Extract the following information from the text below:\n"
            f"- Names of people or entities\n"
            f"- Important dates\n"
            f"- Key figures (numbers, statistics)\n"
            f"- Main key points\n\n"
            f"Text:\n{combined_text}"
        )
        return self.llm.generate_response(prompt)

    def compare_documents(self, chunks1: List[Dict[str, Any]], chunks2: List[Dict[str, Any]]) -> str:
        """
        Compares two documents for differences and similarities.
        """
        if not chunks1 and not chunks2:
            return "Please provide two documents to compare."

        text1 = "\n".join([c['text'] for c in chunks1]) if chunks1 else "Document 1 is empty."
        text2 = "\n".join([c['text'] for c in chunks2]) if chunks2 else "Document 2 is empty."

        prompt = (
            f"Compare the following two documents. Identify similarities, differences, and key points of divergence.\n\n"
            f"Document 1:\n{text1}\n\n"
            f"Document 2:\n{text2}"
        )
        return self.llm.generate_response(prompt)

    def answer_question(self, query: str, chunks: List[Dict[str, Any]]) -> str:
        """
        Answers a question based strictly on the provided context.
        """
        if not chunks:
            return "I'm sorry, but I don't have any context to answer your question. Please upload a document."
        context_text = "\n".join([c['text'] for c in chunks])
        prompt = (
            f"You are a helpful assistant. Answer the question based ONLY on the provided context. "
            f"If the answer is not in the context, say you don't know. "
            f"Always include page numbers if available.\n\n"
            f"Context:\n{context_text}\n\n"
            f"Question: {query}"
        )
        return self.llm.generate_response(prompt)

    def generate_exam_questions(self, query: str, chunks: List[Dict[str, Any]]) -> str:
        """
        Generates examination questions based on the context.
        """
        if not chunks:
            return "Please upload a document first to generate questions."
        context_text = "\n".join([c['text'] for c in chunks])
        prompt = (
            f"Based on the following context, generate 3 important questions.\n\n"
            f"Context:\n{context_text}"
        )
        return self.llm.generate_response(prompt)
