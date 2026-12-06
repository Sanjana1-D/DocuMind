from typing import List, Dict, Any
from src.llm_client import LLMClient
from src.vector_store import VectorStore
from src.tools import DocumentTools
import logging
import json

# Configure logging
logger = logging.getLogger(__name__)

class DocuMindAgent:
    """
    The core agent that interprets user intent and routes to the appropriate tool.
    Supports multi-intent detection and multi-document processing.
    """
    def __init__(self, llm_client: LLMClient, vector_store: VectorStore):
        self.llm = llm_client
        self.vector_store = vector_store
        self.tools = DocumentTools(llm_client, vector_store)
        self.context = []

    def _get_available_sources(self) -> List[str]:
        """Returns a list of all source names available in the vector store."""
        sources = set()
        for meta in self.vector_store.metadata:
            if "source" in meta:
                sources.add(meta["source"])
        return sorted(list(sources))

    def handle_request(self, user_query: str) -> str:
        """
        Main entry point for user interaction.
        Identifies and executes multiple operations requested in a single query.
        """
        available_sources = self._get_available_sources()

        # 1. Intent Extraction
        # We use the LLM to parse the query into a structured format.
        prompt = f"""
You are an assistant that helps users interact with a document database.
The user has submitted a query. Your job is to identify the requested actions and the documents they apply to.

Available Documents:
{', '.join(available_sources) if available_sources else 'None'}

Instructions:
1. Identify the actions: "summarize", "extract", "compare", "qa", "exam_questions".
2. Identify the target documents for each action.
3. If a query involves multiple actions (e.g., "Summarize and extract"), include both.
4. If a query involves comparing two documents, specify both in the compare action.

Respond ONLY in valid JSON format with this structure:
{{
    "actions": [
        {{
            "type": "summarize" | "extract" | "compare" | "qa" | "exam_questions",
            "sources": ["doc1.pdf", "doc2.txt"],
            "query": "the specific question or instruction for this action"
        }}
    ]
}}

User Query: {user_query}
"""
        try:
            response = self.llm.generate_response(prompt)
            # Strip markdown code blocks if present
            clean_response = response.replace("```json", "").replace("```", "").strip()
            parsed = json.loads(clean_response)
            actions = parsed.get("actions", [])
        except Exception as e:
            logger.error(f"Failed to parse intent: {e}")
            # Fallback to a simple QA if parsing fails
            return self.tools.answer_question(user_query, self.vector_store.search(user_query))

        if not actions:
            return "I'm sorry, I couldn't identify any clear actions to perform. Could you please rephrase your request?"

        results = []
        for action in actions:
            action_type = action.get("type")
            sources = action.get("sources", [])
            query = action.get("query", "")

            logger.info(f"Executing action: {action_type} on {sources}")

            if action_type == "summarize":
                # Summarize requires all chunks from the specified sources
                all_chunks = []
                for src in sources:
                    all_chunks.extend(self.vector_store.get_all_chunks_for_source(src))

                if all_chunks:
                    results.append(self.tools.summarize(all_chunks, detailed=True))
                else:
                    results.append(f"No content found for sources: {sources}")

            elif action_type == "extract":
                all_chunks = []
                for src in sources:
                    all_chunks.extend(self.vector_store.get_all_chunks_for_source(src))

                if all_chunks:
                    results.append(self.tools.extract_information(all_chunks))
                else:
                    results.append(f"No content found for sources: {sources}")

            elif action_type == "compare":
                # Comparison usually needs at least two sources
                if len(sources) < 2:
                    results.append("Please provide at least two documents to compare.")
                else:
                    # Correctly identify source-to-chunk mapping
                    chunks1 = []
                    chunks2 = []
                    # We'll just take the first two unique sources provided in the query
                    processed_sources = set()
                    for src in sources:
                        if src not in processed_sources:
                            if not chunks1:
                                chunks1.extend(self.vector_store.get_all_chunks_for_source(src))
                            elif not chunks2:
                                chunks2.extend(self.vector_store.get_all_chunks_for_source(src))
                                processed_sources.add(src)
                            else:
                                break
                            processed_sources.add(src)
                        else:
                            continue

                    if chunks1 and chunks2:
                        results.append(self.tools.compare_documents(chunks1, chunks2))
                    else:
                        results.append("Could not retrieve enough content to compare.")

            elif action_type == "qa":
                # QA usually relies on similarity search
                chunks = self.vector_store.search(query, k=5)
                results.append(self.tools.answer_question(query, chunks))

            elif action_type == "exam_questions":
                chunks = self.vector_store.search(query, k=5)
                results.append(self.tools.generate_exam_questions(query, chunks))

            else:
                results.append(f"Unknown action type: {action_type}")

                    # Join results after all actions are completed
        if results:
            return "\n\n".join(results)

        return "I'm sorry, I couldn't perform any of the requested actions."
