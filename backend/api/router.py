import os
import uuid
import logging
from typing import Dict, Any

from fastapi import APIRouter, HTTPException, Depends

from backend.api.models import (
    YouTubeRequest, WebsiteRequest, QuestionRequest,
    SummaryResponse, QuestionResponse, ContentType, SummaryType
)
from backend.utils.document_loaders import YoutubeContentLoader, WebsiteContentLoader
from backend.utils.embeddings import VectorStoreManager
from backend.utils.summarization import MapReduceSummarizer, RefineSummarizer
from backend.utils.qa import QuestionAnswering

router = APIRouter()

# In-memory storage for vector stores by session ID
# In production, you might want to use a more persistent solution
session_stores: Dict[str, Any] = {}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@router.post("/summarize/youtube", response_model=SummaryResponse)
async def summarize_youtube(request: YouTubeRequest):
    """Summarize a YouTube video"""
    try:
        logger.info(f"Processing YouTube video: {request.url}")

        # Load and process YouTube content
        loader = YoutubeContentLoader(
            video_url=request.url,
            add_video_info=True,
            language=request.language,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap
        )
        documents = loader.load_and_split()

        if not documents:
            raise HTTPException(
                status_code=400, 
                detail="No content could be extracted from the YouTube video. This could be due to: "
                       "1) No transcript/captions available, "
                       "2) Video is private or restricted, "
                       "3) Video URL is invalid, "
                       "4) YouTube API limitations"
            )

        # Create vector store
        session_id = str(uuid.uuid4())
        persist_directory = os.path.join(os.getenv("PERSIST_DIRECTORY", "db"), session_id)
        vector_store_manager = VectorStoreManager(persist_directory, request.vector_store_type.value)
        vector_store = vector_store_manager.create_vector_store(documents)

        # Store for future Q&A
        session_stores[session_id] = vector_store

        # Select summarizer based on request
        if request.summary_type == SummaryType.MAP_REDUCE:
            summarizer = MapReduceSummarizer(model_name=request.model_name)
        else:
            summarizer = RefineSummarizer(model_name=request.model_name)

        # Generate summary
        summary = summarizer.summarize(documents)

        # Extract metadata for response
        metadata = {}
        if documents and hasattr(documents[0], "metadata"):
            # Get video metadata from the first document
            first_doc = documents[0]
            for key in ["title", "author", "publish_date", "length", "view_count"]:
                if key in first_doc.metadata:
                    metadata[key] = first_doc.metadata[key]

        # Create source documents for response
        source_docs = [
            {"content": doc.page_content, "metadata": doc.metadata}
            for doc in documents[:5]  # Limit to first 5 for response size
        ]

        return SummaryResponse(
            session_id=session_id,
            content_type=ContentType.YOUTUBE,
            summary=summary,
            source_documents=source_docs,
            metadata=metadata
        )

    except Exception as e:
        logger.error(f"Error processing YouTube video: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/summarize/website", response_model=SummaryResponse)
async def summarize_website(request: WebsiteRequest):
    """Summarize website content"""
    try:
        logger.info(f"Processing websites: {request.urls}")

        # Load and process website content
        loader = WebsiteContentLoader(
            urls=request.urls,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap
        )
        documents = loader.load_and_split()

        if not documents:
            raise HTTPException(status_code=400, detail="No content could be extracted from the provided URLs")

        # Create vector store
        session_id = str(uuid.uuid4())
        persist_directory = os.path.join(os.getenv("PERSIST_DIRECTORY", "db"), session_id)
        vector_store_manager = VectorStoreManager(persist_directory, request.vector_store_type.value)
        vector_store = vector_store_manager.create_vector_store(documents)

        # Store for future Q&A
        session_stores[session_id] = vector_store

        # Select summarizer based on request
        if request.summary_type == SummaryType.MAP_REDUCE:
            summarizer = MapReduceSummarizer(model_name=request.model_name)
        else:
            summarizer = RefineSummarizer(model_name=request.model_name)

        # Generate summary
        summary = summarizer.summarize(documents)

        # Extract metadata for response
        metadata = {"urls": request.urls}

        # Create source documents for response
        source_docs = [
            {"content": doc.page_content, "metadata": doc.metadata}
            for doc in documents[:5]  # Limit to first 5 for response size
        ]

        return SummaryResponse(
            session_id=session_id,
            content_type=ContentType.WEBSITE,
            summary=summary,
            source_documents=source_docs,
            metadata=metadata
        )

    except Exception as e:
        logger.error(f"Error processing websites: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/qa", response_model=QuestionResponse)
async def answer_question(request: QuestionRequest):
    """Answer a question about previously summarized content"""
    try:
        logger.info(f"Answering question for session {request.session_id}")

        # Retrieve the vector store for this session
        if request.session_id not in session_stores:
            raise HTTPException(status_code=404, detail=f"No session found with ID: {request.session_id}")

        vector_store = session_stores[request.session_id]
        retriever = vector_store.as_retriever()

        # Create QA chain
        qa = QuestionAnswering(model_name=request.model_name)
        qa_chain = qa.create_qa_chain(retriever)

        # Answer the question
        result = qa.answer_question(qa_chain, request.question)

        # Create source documents for response
        source_docs = [
            {"content": doc.page_content, "metadata": doc.metadata}
            for doc in result.get("source_documents", [])
        ]

        return QuestionResponse(
            answer=result["answer"],
            source_documents=source_docs
        )

    except Exception as e:
        logger.error(f"Error answering question: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
