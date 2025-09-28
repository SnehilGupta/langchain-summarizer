import os
import logging
from typing import List, Dict, Any, Optional

from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document
from langchain_community.vectorstores import FAISS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VectorStoreManager:
    """Manages vector store operations for document embeddings"""

    def __init__(self, persist_directory: str = "db"):
        self.persist_directory = persist_directory
        self.embeddings = OpenAIEmbeddings()

    def create_vector_store(self, documents: List[Document]) -> FAISS:
        """Create a FAISS vector store from documents"""
        try:
            logger.info(f"Creating faiss vector store with {len(documents)} documents")

            vector_store = FAISS.from_documents(documents, self.embeddings)
            # Save the vector store
            os.makedirs(self.persist_directory, exist_ok=True)
            vector_store.save_local(self.persist_directory)
            return vector_store

        except Exception as e:
            logger.error(f"Error creating vector store: {str(e)}")
            raise

    def load_vector_store(self) -> FAISS:
        """Load an existing FAISS vector store"""
        try:
            logger.info(f"Loading faiss vector store from {self.persist_directory}")
            return FAISS.load_local(self.persist_directory, self.embeddings)

        except Exception as e:
            logger.error(f"Error loading vector store: {str(e)}")
            raise

    def similarity_search(self, vector_store: Any, query: str, k: int = 4) -> List[Document]:
        """Perform similarity search on the vector store"""
        try:
            logger.info(f"Performing similarity search for query: {query}")
            return vector_store.similarity_search(query, k=k)
        except Exception as e:
            logger.error(f"Error performing similarity search: {str(e)}")
            raise
