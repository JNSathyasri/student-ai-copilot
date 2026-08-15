"""
Retrieval-Augmented Generation (RAG) Pipeline
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings

from config.config import settings
from config.logger import logger
from src.embeddings import EmbeddingManager
import os



class SentenceTransformerEmbeddings(Embeddings):
    """
    LangChain wrapper around our EmbeddingManager.
    """

    def __init__(self) -> None:

        self.manager = EmbeddingManager()

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        return self.manager.embed_documents(texts)

    def embed_query(
        self,
        text: str,
    ) -> list[float]:

        return self.manager.embed_query(text)


class RAGPipeline:
    """
    Build and query the FAISS knowledge base.
    """

    def __init__(
        self,
        knowledge_dir: Path = Path("docs/knowledge"),
    ) -> None:

        self.knowledge_dir = knowledge_dir

        self.embeddings = SentenceTransformerEmbeddings()

        self.vectorstore = None

        logger.info(
            "Initializing RAG Pipeline..."
        )

    def save_index(self) -> None:
        """
        Save FAISS vector store to disk.
        """

        if self.vectorstore is None:
            raise RuntimeError(
                "Vector store has not been built."
            )

        settings.VECTORSTORE_PATH.mkdir(
            parents=True,
            exist_ok=True,
        )
        self.vectorstore.save_local(
            str(settings.VECTORSTORE_PATH)
        )

        logger.info(
            "FAISS index saved to %s",
            settings.VECTORSTORE_PATH,
        )
    
    def load_index(self) -> bool:
        """
        Load FAISS index from disk.
        """

        index_file = (
            settings.VECTORSTORE_PATH / "index.faiss"
        )

        if not index_file.exists():
            return False

        self.vectorstore = FAISS.load_local(
            str(settings.VECTORSTORE_PATH),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )

        logger.info(
            "Existing FAISS index loaded."
        )

        return True

    def load_documents(
        self,
    ) -> list[Document]:

        documents = []

        for file in sorted(
            self.knowledge_dir.glob("*.md")
        ):

            logger.info(
                "Loading %s",
                file.name,
            )

            text = file.read_text(
                encoding="utf-8"
            )

            documents.append(

                Document(

                    page_content=text,

                    metadata={
                        "source": file.name,
                    },
                )
            )

        logger.info(
            "Loaded %d documents.",
            len(documents),
        )

        return documents

    def split_documents(
        self,
        documents: list[Document],
    ) -> list[Document]:

        splitter = RecursiveCharacterTextSplitter(

            chunk_size=500,

            chunk_overlap=100,
        )

        chunks = splitter.split_documents(
            documents
        )

        logger.info(
            "Generated %d chunks.",
            len(chunks),
        )

        return chunks

    def build_index(
        self,
    ) -> None:
        if self.load_index():
            return

        documents = self.load_documents()

        chunks = self.split_documents(
            documents
        )

        self.vectorstore = FAISS.from_documents(

            chunks,

            self.embeddings,
        )

        logger.info(
            "FAISS index built successfully."
        )

        self.save_index()

    def search(
        self,
        query: str,
        k: int = 3,
    ) -> list[Document]:

        if self.vectorstore is None:

            raise RuntimeError(
                "Vector store not initialized."
            )

        logger.info(
            "Searching knowledge base..."
        )

        return self.vectorstore.similarity_search(

            query,

            k=k,
        )

    def retrieve_context(
        self,
        query: str,
        k: int = 3,
    ) -> str:

        docs = self.search(

            query,

            k=k,
        )

        context = "\n\n".join(

            f"[{d.metadata['source']}]\n{d.page_content}"

            for d in docs
        )

        return context