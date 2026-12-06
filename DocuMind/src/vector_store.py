import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Union
import os
import pickle
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VectorStore:
    """
    Handles embedding generation, storage, and retrieval using FAISS.
    Designed for semantic search over document chunks.
    """
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', dimension: int = 384):
        """
        Initialize the vector store.
        :param model_name: The name of the sentence-transformer model.
        :param dimension: The dimension of the embeddings (384 for all-MiniLM-L6-v2).
        """
        logger.info(f"Initializing VectorStore with model: {model_name}")
        self.model = SentenceTransformer(model_name, token=False)
        self.dimension = dimension

        # IndexFlatIP (Inner Product) works well for Cosine Similarity
        # when vectors are normalized.
        self.index = faiss.IndexFlatIP(dimension)
        self.values = []
        self.metadata = []

    def add_documents(self, chunks: List[Dict[str, Any]]):
        """
        Add a list of chunks to the index.
        :param chunks: A list of dictionaries, each containing 'text', 'page', and 'metadata'.
        """
        if not chunks:
            logger.warning("No chunks provided to add_documents.")
            return

        logger.info(f"Indexing {len(chunks)} chunks.")
        texts = [chunk['text'] for chunk in chunks]

        # Generate embeddings
        embeddings = self.model.encode(texts).astype('float32')

        # Normalize for Cosine Similarity
        faiss.normalize_L2(embeddings)

        # Add to FAISS index
        self.index.add(embeddings)

        # Store values and metadata for retrieval
        # We extend the existing lists to support multi-document indexing
        self.values.extend([chunk['text'] for chunk in chunks])

        # Sync metadata
        self.metadata.extend([
            {
                "page": chunk.get("page"),
                "source": chunk["metadata"].get("source"),
                "start_index": chunk["metadata"].get("start_index"),
                "end_index": chunk["metadata"].get("end_index")
            }
            for chunk in chunks
        ])

        logger.info("Successfully added documents to index.")

    def search(self, query: str, k: int = 4) -> List[Dict[str, Any]]:
        """
        Search for the most relevant chunks based on a query.
        :param query: The user query.
        :param k: Number of results to return.
        :return: List of dictionaries containing the relevant text and metadata.
        """
        if not self.values:
            return []

        # Safety check: Ensure index matches the length of stored values
        if self.index.ntotal == 0:
            return []

        query_embedding = self.model.encode([query]).astype('float32')
        faiss.normalize_L2(query_embedding)

        # Perform search
        # We use min(k, self.index.ntotal) to avoid out of bounds errors if k > total available
        search_k = min(k, self.index.ntotal)
        distances, indices = self.index.search(query_embedding, search_k)

        results = []
        for i, idx in enumerate(indices[0]):
            # Ensure valid index before access
            if idx != -1 and idx < len(self.values):
                results.append({
                    "text": self.values[idx],
                    "score": float(distances[0][i]),
                    "metadata": self.metadata[idx]
                })

        # Sort by score descending (most similar first)
        results = sorted(results, key=lambda x: x['score'], reverse=True)
        return results

    def save_index(self, folder_path: str):
        """Save the index and data to disk.
        :param folder_path: Directory to save files into.
        """
        os.makedirs(folder_path, exist_ok=True)
        index_path = os.path.join(folder_path, "index.faiss")
        values_path = os.path.join(folder_path, "values.pkl")
        metadata_path = os.path.join(folder_path, "metadata.pkl")

        faiss.write_index(self.index, index_path)
        with open(values_path, "wb") as f:
            pickle.dump(self.values, f)
        with open(metadata_path, "wb") as f:
            pickle.dump(self.metadata, f)
        logger.info(f"Index saved to {folder_path}")

    def load_index(self, folder_path: str):
        """Load the index from disk.
        :param folder_path: Directory to load files from.
        """
        index_path = os.path.join(folder_path, "index.faiss")
        values_path = os.path.join(folder_path, "values.pkl")
        metadata_path = os.path.join(folder_path, "metadata.pkl")

        if not os.path.exists(index_path):
            logger.warning(f"Index file not found at {index_path}")
            return

        # Clear existing data before loading
        self.values = []
        self.metadata = []

        self.index = faiss.read_index(index_path)
        with open(values_path, "rb") as f:
            self.values = pickle.load(f)
        with open(metadata_path, "rb") as f:
            self.metadata = pickle.load(f)
        logger.info(f"Index loaded from {folder_path}")

    def get_all_chunks_for_source(self, source_name: str) -> List[Dict[str, Any]]:
        """
        Retrieve all chunks associated with a specific source.
        :param source_name: The name of the source (e.g., filename).
        :return: A list of chunks.
        """
        results = []
        for i, meta in enumerate(self.metadata):
            if meta.get("source") == source_name:
                results.append({
                    "text": self.values[i],
                    "score": 1.0,
                    "metadata": meta
                })
        return results
