import os
import json
import logging
import requests
import streamlit as st
from typing import List, Dict, Any, Optional, Union

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# API settings
API_URL = os.getenv("API_URL", "http://localhost:8000/api/v1")

# Page configuration
st.set_page_config(
    page_title="GenAI Content Summarizer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        margin-bottom: 1rem;
    }
    .subheader {
        font-size: 1.5rem;
        margin-bottom: 1.5rem;
    }
    .summary-box {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 20px;
    }
    .source-box {
        background-color: #e6f3ff;
        border-radius: 5px;
        padding: 10px;
        margin-bottom: 10px;
        border-left: 3px solid #4b91f7;
    }
    .stProgress > div > div > div > div {
        background-color: #4b91f7;
    }
    .highlight {
        background-color: #ffffb3;
        padding: 2px 5px;
        border-radius: 3px;
    }
</style>
""", unsafe_allow_html=True)

# Helper functions
def call_api(endpoint: str, data: Dict) -> Dict:
    """Call the backend API"""
    try:
        url = f"{API_URL}/{endpoint}"
        response = requests.post(url, json=data)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"API Error: {str(e)}")
        logger.error(f"API Error: {str(e)}")
        return {}

def is_youtube_url(url: str) -> bool:
    """Check if URL is a YouTube URL"""
    youtube_patterns = [
        "youtube.com/watch",
        "youtu.be/",
        "youtube.com/shorts/"
    ]
    return any(pattern in url for pattern in youtube_patterns)

def process_content(content_type: str, urls: List[str], options: Dict) -> Dict:
    """Process content based on type (YouTube or website)"""
    if content_type == "youtube":
        # Ensure only one YouTube URL
        if len(urls) != 1:
            st.error("Please provide exactly one YouTube URL for processing")
            return {}

        data = {
            "url": urls[0],
            "summary_type": options["summary_type"],
            "model_name": options["model_name"],
            "language": options["language"],
            "chunk_size": options["chunk_size"],
            "chunk_overlap": options["chunk_overlap"],
            "vector_store_type": options["vector_store_type"]
        }
        return call_api("summarize/youtube", data)

    elif content_type == "website":
        data = {
            "urls": urls,
            "summary_type": options["summary_type"],
            "model_name": options["model_name"],
            "chunk_size": options["chunk_size"],
            "chunk_overlap": options["chunk_overlap"],
            "vector_store_type": options["vector_store_type"]
        }
        return call_api("summarize/website", data)

    return {}

# Session state initialization
if "session_id" not in st.session_state:
    st.session_state.session_id = None

if "content_type" not in st.session_state:
    st.session_state.content_type = None

if "summary" not in st.session_state:
    st.session_state.summary = None

if "source_documents" not in st.session_state:
    st.session_state.source_documents = []

if "metadata" not in st.session_state:
    st.session_state.metadata = {}

if "processing" not in st.session_state:
    st.session_state.processing = False

# Header
st.markdown('<h1 class="main-header">🧠 GenAI Content Summarization Platform</h1>', unsafe_allow_html=True)
st.markdown('<p class="subheader">Summarize YouTube videos and websites using AI</p>', unsafe_allow_html=True)

# Main content area
tab1, tab2 = st.tabs(["Summarization", "Q&A"])

with tab1:
    # Sidebar for options
    with st.sidebar:
        st.header("Summarization Options")

        summary_type = st.selectbox(
            "Summarization Strategy",
            options=["map_reduce", "refine"],
            index=0,
            help="Map-reduce processes chunks in parallel, while refine builds summary iteratively"
        )

        model_name = st.selectbox(
            "LLM Model",
            options=["gpt-3.5-turbo", "gpt-4"],
            index=0,
            help="Select the language model to use for summarization"
        )

        language = st.selectbox(
            "Language (for YouTube)",
            options=["en", "es", "fr", "de", "zh", "ja"],
            index=0,
            format_func=lambda x: {
                "en": "English", "es": "Spanish", "fr": "French",
                "de": "German", "zh": "Chinese", "ja": "Japanese"
            }.get(x, x),
            help="Language for YouTube video transcription"
        )

        vector_store_type = st.selectbox(
            "Vector Store Type",
            options=["faiss", "chroma"],
            index=0,
            help="Vector database for storing document embeddings"
        )

        advanced_options = st.expander("Advanced Options")
        with advanced_options:
            chunk_size = st.slider(
                "Chunk Size",
                min_value=500,
                max_value=2000,
                value=1000,
                step=100,
                help="Size of text chunks for processing"
            )

            chunk_overlap = st.slider(
                "Chunk Overlap",
                min_value=0,
                max_value=500,
                value=200,
                step=50,
                help="Overlap between text chunks"
            )

    # Main input area
    input_method = st.radio(
        "Input Method",
        options=["URL Input", "Multi-URL Input"],
        horizontal=True
    )

    urls = []

    if input_method == "URL Input":
        url = st.text_input("Enter a YouTube URL or website URL")
        if url:
            urls = [url]
    else:
        urls_text = st.text_area("Enter multiple website URLs (one per line)")
        if urls_text:
            urls = [url.strip() for url in urls_text.split("\n") if url.strip()]

    # Process button
    if urls and st.button("Process Content"):
        st.session_state.processing = True

        # Determine content type
        if len(urls) == 1 and is_youtube_url(urls[0]):
            content_type = "youtube"
            st.info("Processing YouTube video...")
        else:
            content_type = "website"
            st.info(f"Processing {len(urls)} website(s)...")

        # Collect options
        options = {
            "summary_type": summary_type,
            "model_name": model_name,
            "language": language,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "vector_store_type": vector_store_type
        }

        # Show progress bar
        progress_bar = st.progress(0)
        for i in range(100):
            # Simulate progress (in a real app, this would reflect actual progress)
            import time
            time.sleep(0.01)
            progress_bar.progress(i + 1)

        # Process content
        result = process_content(content_type, urls, options)

        if result:
            # Store results in session state
            st.session_state.session_id = result.get("session_id")
            st.session_state.content_type = result.get("content_type")
            st.session_state.summary = result.get("summary")
            st.session_state.source_documents = result.get("source_documents", [])
            st.session_state.metadata = result.get("metadata", {})

            # Refresh page to show results
            st.success("Content processed successfully!")
            st.experimental_rerun()

        st.session_state.processing = False

    # Display results
    if not st.session_state.processing and st.session_state.summary:
        # Show summary
        st.subheader("Summary")
        st.markdown(f'<div class="summary-box">{st.session_state.summary}</div>', unsafe_allow_html=True)

        # Show metadata
        if st.session_state.metadata:
            with st.expander("Content Metadata"):
                if st.session_state.content_type == "youtube":
                    # YouTube metadata
                    if "title" in st.session_state.metadata:
                        st.markdown(f"**Title:** {st.session_state.metadata['title']}")
                    if "author" in st.session_state.metadata:
                        st.markdown(f"**Channel:** {st.session_state.metadata['author']}")
                    if "length" in st.session_state.metadata:
                        st.markdown(f"**Length:** {st.session_state.metadata['length']} seconds")
                    if "view_count" in st.session_state.metadata:
                        st.markdown(f"**Views:** {st.session_state.metadata['view_count']}")
                else:
                    # Website metadata
                    if "urls" in st.session_state.metadata:
                        st.markdown("**Processed URLs:**")
                        for url in st.session_state.metadata["urls"]:
                            st.markdown(f"- {url}")

        # Show source documents
        if st.session_state.source_documents:
            with st.expander("Source Content Chunks"):
                for i, doc in enumerate(st.session_state.source_documents):
                    st.markdown(f'<div class="source-box">**Chunk {i+1}**<br>{doc["content"]}</div>', unsafe_allow_html=True)

with tab2:
    # Only enable Q&A if there's an active session with processed content
    if st.session_state.session_id:
        st.header("Ask Questions About the Content")

        question = st.text_input("Enter your question")

        if question and st.button("Ask"):
            st.info("Processing your question...")

            # Call Q&A API
            data = {
                "session_id": st.session_state.session_id,
                "question": question,
                "model_name": model_name
            }
            result = call_api("qa", data)

            if result and "answer" in result:
                st.subheader("Answer")
                st.markdown(f'<div class="summary-box">{result["answer"]}</div>', unsafe_allow_html=True)

                # Show source documents used for answering
                if "source_documents" in result and result["source_documents"]:
                    with st.expander("Sources Used for Answer"):
                        for i, doc in enumerate(result["source_documents"]):
                            st.markdown(f'<div class="source-box">**Source {i+1}**<br>{doc["content"]}</div>', unsafe_allow_html=True)
    else:
        st.info("Process content in the Summarization tab first to enable Q&A")

# Footer
st.markdown("---")
st.markdown(
    """<div style='text-align: center'>
    <p>Built with LangChain, OpenAI, and Streamlit</p>
    </div>""",
    unsafe_allow_html=True
)
