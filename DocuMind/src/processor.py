import fitz  # PyMuPDF
from typing import List, Dict, Any, Union
import os
import re

class DocumentProcessor:
    """
    Handles the extraction and preprocessing of text from PDF and TXT files.
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def extract_text(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Extracts text from a PDF or TXT file.
        Returns a list of dictionaries containing text, page number, and metadata.
        """
        ext = os.path.splitext(file_path)[1].lower()
        if ext == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            return [{"text": content, "page": 1, "metadata": {"source": file_path}}]

        elif ext == '.pdf':
            docs = []
            with fitz.open(file_path) as doc:
                for page_num, page in enumerate(doc):
                    text = page.get_text("text")
                    if text.strip():
                        docs.append({
                            "text": text,
                            "page": page_num + 1,
                            "metadata": {"source": file_path}
                        })
            return docs
        else:
            raise ValueError(f"Unsupported file format: {ext}")

    def chunk_text(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Splits documents into overlapping chunks for better retrieval.
        """
        all_chunks = []
        for doc in documents:
            text = doc["text"]
            page = doc["page"]
            source = doc["metadata"]["source"]

            # Simple split by characters, but we'll try to avoid splitting words
            # For a production app, we'd use a recursive character splitter
            start = 0
            while start < len(text):
                end = start + self.chunk_size
                chunk_text = text[start:end]

                all_chunks.append({
                    "text": chunk_text,
                    "page": page,
                    "metadata": {
                        "source": source,
                        "start_index": start,
                        "end_index": end
                    }
                })

                if end >= len(text):
                    break
                start = end - self.chunk_overlap

                # Ensure we don't get stuck in a loop if chunk_overlap >= chunk_size
                if start >= end and end < len(text):
                    start += 1

        return all_chunks

def process_document(file_paths: Union[str, List[str]]) -> List[Dict[str, Any]]:
    """
    Utility function to process one or more documents from start to chunked output.

    :param file_paths: A single file path (str) or a list of file paths (List[str]).
    :return: A flattened list of chunks for all processed documents.
    """
    processor = DocumentProcessor()
    all_chunks = []

    if isinstance(file_paths, str):
        raw_docs = processor.extract_text(file_paths)
        all_chunks.extend(processor.chunk_text(raw_docs))
    elif isinstance(file_paths, list):
        for path in file_paths:
            if path and os.path.exists(path):
                raw_docs = processor.extract_text(path)
                all_chunks.extend(processor.chunk_text(raw_docs))
    else:
        logger.error(f"Invalid input type for process_document: {type(file_paths)}")
        return []

    return all_chunks

