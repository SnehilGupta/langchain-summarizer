# GenAI Content Summarization Platform

A multi-modal GenAI summarization platform that ingests both YouTube videos and website URLs, processes the content via an LLM-powered pipeline using LangChain, and outputs concise, user-friendly summaries.

## Features

### Content Support
- **YouTube videos**: Downloads audio, transcribes speech, splits into semantic chunks, embeds, and summarizes per segment.
- **Webpages**: Fetches HTML content, extracts meaningful text, chunks for processing, and summarizes.

### LangChain-based Pipeline
- **Document loaders**: Uses YoutubeLoader and UnstructuredURLLoader for content ingestion.
- **Vector store**: Implements embeddings with FAISS or Chroma for efficient content retrieval.
- **Summarization chains**: Supports map-reduce and refine strategies for optimal summarization.
- **Q&A functionality**: Enables follow-up queries over the processed content.

### Frontend
- **Streamlit UI**: Provides an intuitive interface for inputting URLs and viewing summaries.
- **Progress visualization**: Shows processing steps and content structure.
- **Interactive Q&A**: Allows users to ask questions about the summarized content.

### Backend
- **FastAPI**: Serves the LangChain pipeline as a RESTful API.
- **Modular design**: Separates content loading, processing, and summarization concerns.
- **Stateful sessions**: Maintains context for follow-up questions.

## Architecture

```
┌─────────────┐    ┌──────────────────────────────────┐    ┌─────────────┐
│  Streamlit  │◄───┤  FastAPI (LangChain Pipeline)    │◄───┤  Content    │
│  Frontend   │───►│  - Document Loaders              │───►│  Sources    │
└─────────────┘    │  - Vector Store                  │    │  - YouTube  │
                   │  - Summarization Chains          │    │  - Websites │
                   │  - Question Answering            │    └─────────────┘
                   └──────────────────────────────────┘
```

## Setup

### Prerequisites
- Python 3.8+
- Docker and Docker Compose (optional, for containerized deployment)

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd genai-summarization-platform
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables:
```bash
cp .env.example .env
# Edit .env to add your API keys (OpenAI, etc.)
```

### Running Locally

1. Start the backend API:
```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

2. Start the Streamlit frontend (in a separate terminal):
```bash
streamlit run frontend/app.py
```

3. Open your browser at http://localhost:8501

### Running with Docker

1. Build and start the containers:
```bash
docker-compose up --build
```

2. Open your browser at http://localhost:8501

## Usage

### Summarizing Content

1. Choose the input method (single URL or multiple URLs)
2. Enter YouTube URL(s) or website URL(s)
3. Configure summarization options (optional)
4. Click "Process Content"
5. View the generated summary and source content chunks

### Asking Questions

1. After content has been processed, go to the Q&A tab
2. Enter your question about the content
3. View the AI-generated answer and supporting sources

## Development

### Project Structure

```
├── backend/            # FastAPI backend
│   ├── api/           # API endpoints and models
│   ├── utils/         # Utility functions
│   └── main.py        # FastAPI application entry point
├── frontend/          # Streamlit frontend
│   └── app.py         # Streamlit application
├── db/                # Vector store persistence
├── requirements.txt   # Python dependencies
├── Dockerfile         # Backend container definition
├── Dockerfile.streamlit # Frontend container definition
└── docker-compose.yml # Multi-container setup
```

## Deployment

This application can be deployed to various cloud platforms:

### Cloud Deployment Options

- **AWS**: Deploy as ECS containers or Lambda functions
- **GCP**: Deploy on Cloud Run or GKE
- **Azure**: Deploy on App Service or AKS
- **Streamlit Cloud**: Deploy the frontend directly

## License

MIT

## Acknowledgements

- [LangChain](https://www.langchain.com/)
- [OpenAI](https://openai.com/)
- [Streamlit](https://streamlit.io/)
- [FastAPI](https://fastapi.tiangolo.com/)
