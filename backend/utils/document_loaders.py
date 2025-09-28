import os
import logging
from typing import List, Dict, Any, Optional

from langchain_community.document_loaders import YoutubeLoader
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ContentLoader:
    """Base class for loading content from different sources"""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len
        )

    def load_and_split(self) -> List[Document]:
        """Load content and split into manageable chunks"""
        raise NotImplementedError("Subclasses must implement this method")


class YoutubeContentLoader(ContentLoader):
    """Load and process YouTube video content"""

    def __init__(self, video_url: str, add_video_info: bool = True, language: str = 'en', 
                 chunk_size: int = 1000, chunk_overlap: int = 200):
        super().__init__(chunk_size, chunk_overlap)
        self.video_url = video_url
        self.add_video_info = add_video_info
        self.language = language

    def load_and_split(self) -> List[Document]:
        """Load YouTube transcript and split into chunks"""
        try:
            logger.info(f"Loading YouTube video: {self.video_url}")
            
            # Try multiple methods to load YouTube content
            docs = self._try_load_youtube_content()
            
            if not docs:
                raise Exception("No transcript available for this video")
                
            logger.info(f"Successfully loaded YouTube transcript with {len(docs)} documents")

            # Split documents into chunks
            split_docs = self.text_splitter.split_documents(docs)
            logger.info(f"Split into {len(split_docs)} chunks")

            return split_docs
        except Exception as e:
            logger.error(f"Error loading YouTube content: {str(e)}")
            raise

    def _try_load_youtube_content(self) -> List[Document]:
        """Try multiple methods to load YouTube content"""
        methods = [
            self._load_with_yt_dlp,
            self._load_with_transcript_api,
            self._load_with_langchain_loader
        ]
        
        for method in methods:
            try:
                return method()
            except Exception as e:
                logger.warning(f"Method {method.__name__} failed: {str(e)}")
                continue
        
        return []

    def _load_with_transcript_api(self) -> List[Document]:
        """Load using youtube-transcript-api directly"""
        try:
            import youtube_transcript_api
            import re
            
            # Extract video ID from URL
            video_id = self._extract_video_id(self.video_url)
            if not video_id:
                raise Exception("Could not extract video ID from URL")
            
            # Try to get transcript directly using different API patterns
            transcript_data = None
            
            # Try the module-level function first (newer API)
            try:
                transcript_data = youtube_transcript_api.get_transcript(video_id, languages=[self.language])
                logger.info(f"Found transcript in language: {self.language}")
            except:
                # Try with common fallback languages
                for lang in ['en', 'en-US', 'en-GB']:
                    try:
                        transcript_data = youtube_transcript_api.get_transcript(video_id, languages=[lang])
                        logger.info(f"Found transcript in language: {lang}")
                        break
                    except:
                        continue
                
                # If still no luck, try without specifying language
                if not transcript_data:
                    try:
                        transcript_data = youtube_transcript_api.get_transcript(video_id)
                        logger.info("Found transcript in default language")
                    except:
                        pass
            
            # If module-level didn't work, try class-based approach (older API)
            if not transcript_data:
                try:
                    from youtube_transcript_api import YouTubeTranscriptApi
                    transcript_data = YouTubeTranscriptApi.get_transcript(video_id, languages=[self.language])
                    logger.info(f"Found transcript via class method in language: {self.language}")
                except:
                    # Try fallback languages with class method
                    for lang in ['en', 'en-US', 'en-GB']:
                        try:
                            transcript_data = YouTubeTranscriptApi.get_transcript(video_id, languages=[lang])
                            logger.info(f"Found transcript via class method in language: {lang}")
                            break
                        except:
                            continue
            
            if not transcript_data:
                raise Exception(f"No transcript available for video {video_id}")
            
            # Combine transcript text
            full_text = " ".join([item['text'] for item in transcript_data])
            
            # Create document with metadata
            metadata = {
                'source': self.video_url,
                'video_id': video_id,
                'language': self.language
            }
            
            if self.add_video_info:
                # Try to get video info using yt-dlp
                try:
                    import yt_dlp
                    ydl_opts = {
                        'quiet': True, 
                        'no_warnings': True,
                        'extract_flat': False,
                        'skip_download': True
                    }
                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        info = ydl.extract_info(self.video_url, download=False)
                        metadata.update({
                            'title': info.get('title', ''),
                            'author': info.get('uploader', ''),
                            'view_count': info.get('view_count', 0),
                            'length': info.get('duration', 0),
                            'publish_date': info.get('upload_date', '')
                        })
                except Exception as e:
                    logger.warning(f"Could not get video metadata: {str(e)}")
            
            return [Document(page_content=full_text, metadata=metadata)]
            
        except Exception as e:
            logger.error(f"Failed to load with transcript API: {str(e)}")
            raise

    def _load_with_yt_dlp(self) -> List[Document]:
        """Load using yt-dlp to extract subtitles directly"""
        try:
            import yt_dlp
            import tempfile
            import os
            
            # Extract video ID from URL
            video_id = self._extract_video_id(self.video_url)
            if not video_id:
                raise Exception("Could not extract video ID from URL")
            
            # Configure yt-dlp to extract subtitles
            ydl_opts = {
                'writesubtitles': True,
                'writeautomaticsub': True,
                'subtitleslangs': [self.language, 'en'],
                'skip_download': True,
                'quiet': True,
                'no_warnings': True,
                'subtitlesformat': 'vtt',
            }
            
            with tempfile.TemporaryDirectory() as temp_dir:
                ydl_opts['outtmpl'] = os.path.join(temp_dir, '%(id)s.%(ext)s')
                
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    # Extract info and subtitles
                    info = ydl.extract_info(self.video_url, download=False)
                    
                    # Try to download subtitles
                    try:
                        ydl.download([self.video_url])
                    except:
                        pass  # Continue even if subtitle download fails
                    
                    # Look for subtitle files
                    subtitle_text = ""
                    for file in os.listdir(temp_dir):
                        if file.endswith('.vtt') and video_id in file:
                            subtitle_path = os.path.join(temp_dir, file)
                            with open(subtitle_path, 'r', encoding='utf-8') as f:
                                content = f.read()
                                # Parse VTT format - extract just the text
                                lines = content.split('\n')
                                text_lines = []
                                for line in lines:
                                    line = line.strip()
                                    # Skip VTT headers, timestamps, and empty lines
                                    if (line and 
                                        not line.startswith('WEBVTT') and
                                        not line.startswith('NOTE') and
                                        '-->' not in line and
                                        not line.isdigit()):
                                        text_lines.append(line)
                                subtitle_text = " ".join(text_lines)
                                break
                    
                    if not subtitle_text:
                        raise Exception("No subtitle content found")
                    
                    # Create document with metadata
                    metadata = {
                        'source': self.video_url,
                        'video_id': video_id,
                        'language': self.language
                    }
                    
                    if self.add_video_info and info:
                        metadata.update({
                            'title': info.get('title', ''),
                            'author': info.get('uploader', ''),
                            'view_count': info.get('view_count', 0),
                            'length': info.get('duration', 0),
                            'publish_date': info.get('upload_date', '')
                        })
                    
                    return [Document(page_content=subtitle_text, metadata=metadata)]
            
        except Exception as e:
            logger.error(f"Failed to load with yt-dlp: {str(e)}")
            raise

    def _load_with_langchain_loader(self) -> List[Document]:
        """Load using LangChain's YoutubeLoader"""
        try:
            loader = YoutubeLoader.from_youtube_url(
                self.video_url,
                add_video_info=self.add_video_info,
                language=self.language
            )
            docs = loader.load()
            if not docs:
                raise Exception("LangChain loader returned no documents")
            return docs
        except Exception as e:
            logger.error(f"LangChain loader failed: {str(e)}")
            raise

    def _extract_video_id(self, url: str) -> Optional[str]:
        """Extract video ID from YouTube URL"""
        import re
        patterns = [
            r'(?:youtube\.com/watch\?v=|youtu\.be/)([a-zA-Z0-9_-]{11})',
            r'youtube\.com/embed/([a-zA-Z0-9_-]{11})',
            r'youtube\.com/v/([a-zA-Z0-9_-]{11})'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        return None


class WebsiteContentLoader(ContentLoader):
    """Load and process website content"""

    def __init__(self, urls: List[str], chunk_size: int = 1000, chunk_overlap: int = 200):
        super().__init__(chunk_size, chunk_overlap)
        self.urls = urls

    def load_and_split(self) -> List[Document]:
        """Load website content and split into chunks"""
        try:
            logger.info(f"Loading website content from {len(self.urls)} URLs")
            
            docs = []
            for url in self.urls:
                try:
                    content = self._fetch_url_content(url)
                    if content:
                        doc = Document(page_content=content, metadata={"source": url})
                        docs.append(doc)
                except Exception as e:
                    logger.warning(f"Failed to load content from {url}: {str(e)}")
                    continue
            
            if not docs:
                raise Exception("No content could be loaded from any of the provided URLs")
                
            logger.info(f"Successfully loaded website content with {len(docs)} documents")

            # Split documents into chunks
            split_docs = self.text_splitter.split_documents(docs)
            logger.info(f"Split into {len(split_docs)} chunks")

            return split_docs
        except Exception as e:
            logger.error(f"Error loading website content: {str(e)}")
            raise

    def _fetch_url_content(self, url: str) -> str:
        """Fetch and parse content from a URL using requests and BeautifulSoup"""
        try:
            import requests
            from bs4 import BeautifulSoup
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
                
            # Get text content
            text = soup.get_text()
            
            # Clean up whitespace
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)
            
            return text
            
        except Exception as e:
            logger.error(f"Error fetching content from {url}: {str(e)}")
            raise
