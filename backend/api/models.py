from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field, HttpUrl
from enum import Enum


class ContentType(str, Enum):
    """Types of content that can be processed"""
    YOUTUBE = "youtube"
    WEBSITE = "website"


class SummaryType(str, Enum):
    """Types of summarization strategies"""
    MAP_REDUCE = "map_reduce"
    REFINE = "refine"


class VectorStoreType(str, Enum):
    """Types of vector stores"""
    FAISS = "faiss"
    CHROMA = "chroma"


class YouTubeRequest(BaseModel):
    """Request model for YouTube video summarization"""
    url: str = Field(..., description="YouTube video URL")
    summary_type: SummaryType = Field(default=SummaryType.MAP_REDUCE, description="Summarization strategy")
    model_name: str = Field(default="gpt-3.5-turbo", description="LLM model name")
    language: str = Field(default="en", description="Transcript language")
    chunk_size: int = Field(default=1000, description="Size of text chunks for processing")
    chunk_overlap: int = Field(default=200, description="Overlap between text chunks")
    vector_store_type: VectorStoreType = Field(default=VectorStoreType.FAISS, description="Vector store type")


class WebsiteRequest(BaseModel):
    """Request model for website summarization"""
    urls: List[str] = Field(..., description="List of website URLs to summarize")
    summary_type: SummaryType = Field(default=SummaryType.MAP_REDUCE, description="Summarization strategy")
    model_name: str = Field(default="gpt-3.5-turbo", description="LLM model name")
    chunk_size: int = Field(default=1000, description="Size of text chunks for processing")
    chunk_overlap: int = Field(default=200, description="Overlap between text chunks")
    vector_store_type: VectorStoreType = Field(default=VectorStoreType.FAISS, description="Vector store type")


class QuestionRequest(BaseModel):
    """Request model for asking questions about summarized content"""
    session_id: str = Field(..., description="Session ID for retrieving the vector store")
    question: str = Field(..., description="Question to ask about the content")
    model_name: str = Field(default="gpt-3.5-turbo", description="LLM model name")


class SourceDocument(BaseModel):
    """Model for source document information"""
    content: str = Field(..., description="Content of the document")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Metadata about the document")


class SummaryResponse(BaseModel):
    """Response model for summarization results"""
    session_id: str = Field(..., description="Session ID for future Q&A")
    content_type: ContentType = Field(..., description="Type of content processed")
    summary: str = Field(..., description="Generated summary")
    source_documents: List[SourceDocument] = Field(
        default_factory=list,
        description="List of source documents used for summarization"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata about the processed content"
    )


class QuestionResponse(BaseModel):
    """Response model for Q&A results"""
    answer: str = Field(..., description="Answer to the question")
    source_documents: List[SourceDocument] = Field(
        default_factory=list,
        description="List of source documents used for answering"
    )
