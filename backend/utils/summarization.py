import os
import logging
from typing import List, Dict, Any, Optional

from langchain.schema import Document
from langchain.chains.summarize import load_summarize_chain
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Summarizer:
    """Base class for summarization operations"""

    def __init__(self, model_name: str = "gpt-3.5-turbo", temperature: float = 0.2):
        self.llm = ChatOpenAI(model_name=model_name, temperature=temperature)

    def summarize(self, documents: List[Document]) -> str:
        """Summarize the provided documents"""
        raise NotImplementedError("Subclasses must implement this method")


class MapReduceSummarizer(Summarizer):
    """Implements map-reduce summarization strategy"""

    def __init__(self, model_name: str = "gpt-3.5-turbo", temperature: float = 0.2):
        super().__init__(model_name, temperature)

        # Map prompt - used for summarizing individual chunks
        map_template = """
You are an expert content summarizer. Your task is to create a detailed and informative summary of the following content.

CONTENT:
{text}

SUMMARY:
"""
        self.map_prompt = PromptTemplate(template=map_template, input_variables=["text"])

        # Reduce prompt - used for combining chunk summaries
        reduce_template = """
You are an expert content summarizer. Your task is to create a cohesive, comprehensive, and informative final summary 
of the following partial summaries extracted from a larger document or content.

PARTIAL SUMMARIES:
{text}

Create a well-structured, cohesive final summary that captures all important information and maintains the context.
Make sure your summary is informative, easy to read, and provides valuable insights from the content.

FINAL SUMMARY:
"""
        self.reduce_prompt = PromptTemplate(template=reduce_template, input_variables=["text"])

    def summarize(self, documents: List[Document]) -> str:
        """Summarize using map-reduce chain"""
        try:
            logger.info(f"Starting map-reduce summarization with {len(documents)} documents")

            chain = load_summarize_chain(
                llm=self.llm,
                chain_type="map_reduce",
                map_prompt=self.map_prompt,
                combine_prompt=self.reduce_prompt,
                verbose=os.getenv("DEBUG", "False").lower() == "true"
            )

            result = chain.invoke({"input_documents": documents})
            summary = result.get("output_text", "")

            logger.info("Summarization completed successfully")
            return summary

        except Exception as e:
            logger.error(f"Error during map-reduce summarization: {str(e)}")
            raise


class RefineSummarizer(Summarizer):
    """Implements refine summarization strategy"""

    def __init__(self, model_name: str = "gpt-3.5-turbo", temperature: float = 0.2):
        super().__init__(model_name, temperature)

        # Initial prompt - used for summarizing the first chunk
        initial_template = """
You are an expert content summarizer. Your task is to create a detailed and informative summary of the following content.

CONTENT:
{text}

SUMMARY:
"""
        self.initial_prompt = PromptTemplate(template=initial_template, input_variables=["text"])

        # Refine prompt - used for iteratively improving the summary with new chunks
        refine_template = """
You are an expert content summarizer. You have already created a summary of a portion of content.

EXISTING SUMMARY:
{existing_answer}

NEW CONTENT TO INTEGRATE:
{text}

Create a new, updated summary that incorporates the new content with the existing summary.
The updated summary should be comprehensive, well-structured, and read as a cohesive whole.

UPDATED SUMMARY:
"""
        self.refine_prompt = PromptTemplate(template=refine_template, input_variables=["existing_answer", "text"])

    def summarize(self, documents: List[Document]) -> str:
        """Summarize using refine chain"""
        try:
            logger.info(f"Starting refine summarization with {len(documents)} documents")

            chain = load_summarize_chain(
                llm=self.llm,
                chain_type="refine",
                question_prompt=self.initial_prompt,
                refine_prompt=self.refine_prompt,
                verbose=os.getenv("DEBUG", "False").lower() == "true"
            )

            result = chain.invoke({"input_documents": documents})
            summary = result.get("output_text", "")

            logger.info("Summarization completed successfully")
            return summary

        except Exception as e:
            logger.error(f"Error during refine summarization: {str(e)}")
            raise
