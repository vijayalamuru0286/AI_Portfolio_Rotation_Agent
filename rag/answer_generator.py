from typing import List
import os

from rag.retriever import RetrievedChunk

from rag.grounding import GroundingValidator

from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

class AnswerGenerator:

    def __init__(self):

        api_key = os.getenv("GEMINI_API_KEY")

        genai.configure(api_key=api_key)

        self.model = genai.GenerativeModel(
            "gemini-2.5-flash"
        )
        self.grounding_validator = (
            GroundingValidator()
        )

    def generate_answer(
        self,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> str:

        prompt = self.build_prompt(
            question,
            chunks,
        )

        response = self.model.generate_content(
            prompt
        )
        
        return response.text


    def _build_context(
        self,
        chunks: List[RetrievedChunk],
    ) -> str:

        context_parts = []

        for i, chunk in enumerate(chunks, start=1):

            context_parts.append(
                f"""
    [Document {i}]
    Ticker: {chunk['ticker']}
    Document Type: {chunk['document_type']}
    File Name: {chunk['file_name']}
    Chunk Id: {chunk['chunk_id']}
    {chunk['text']}
    """
            )

        return "\n\n".join(context_parts)

    
    def build_prompt(
        self,
        question: str,
        chunks: List[RetrievedChunk],
    ) -> str:
        
        if not self.grounding_validator.is_grounded(
            chunks
        ):
            return (
                "I could not find that information "
                "in the indexed documents."
            )
 
        context = self._build_context(chunks)

        return f"""
You are an equity research assistant.

Rules:

1. Answer ONLY using information from the provided context.
2. Do NOT invent facts.
3. If the answer is not available in the context, say:

"I could not find that information in the indexed documents."

4. Give a concise but complete answer.
5. Mention the company name when available.
6. For numerical questions, include all relevant figures found in the context.
7. At the end, provide the source documents used.

Format:

Answer:
<answer>

Sources:
- File Name | Chunk Id
- File Name | Chunk Id

Context:
{context}

Question:
{question}

Answer:
"""



