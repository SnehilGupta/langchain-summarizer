import os
import logging
from typing import List, Dict, Any, Optional

from langchain.schema import Document
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class QuestionAnswering:
    """Handles question answering operations over documents"""

    def __init__(self, model_name: str = "gpt-3.5-turbo", temperature: float = 0.2):
        self.llm = ChatOpenAI(model_name=model_name, temperature=temperature)

    def create_qa_chain(self, retriever: Any) -> RetrievalQA:
        """Create a question answering chain with the given retriever"""
        try:
            logger.info("Creating QA chain with retriever")

            # Custom prompt template for Q&A
            template = """
You are an expert AI assistant specializing in answering questions about specific content.
Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

CONTEXT:
{context}

QUESTION: {question}

Provide a comprehensive answer with relevant details from the context.
ANSWER:
"""
            qa_prompt = PromptTemplate(
                template=template,
                input_variables=["context", "question"]
            )

            # Create the chain
            qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",  # stuff all retrieved documents into context
                retriever=retriever,
                return_source_documents=True,
                chain_type_kwargs={"prompt": qa_prompt},
                verbose=os.getenv("DEBUG", "False").lower() == "true"
            )

            return qa_chain

        except Exception as e:
            logger.error(f"Error creating QA chain: {str(e)}")
            raise

    def answer_question(self, qa_chain: RetrievalQA, question: str) -> Dict[str, Any]:
        """Answer a question using the QA chain"""
        try:
            logger.info(f"Answering question: {question}")

            result = qa_chain.invoke({"query": question})

            # Extract answer and source documents
            answer = result.get("result", "")
            source_docs = result.get("source_documents", [])

            return {
                "answer": answer,
                "source_documents": source_docs
            }

        except Exception as e:
            logger.error(f"Error answering question: {str(e)}")
            raise
