from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from core.llm import get_groq_llm
import os 
import time

def call_with_retry(fn, *args, tries=8, **kwargs):
    """Retry on Mistral 429 rate-limit errors, waiting longer each time."""
    for i in range(tries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if "429" in str(e) and i < tries - 1:
                wait = 10 * (i + 1)          # 10s, 20s, 30s...
                print(f"Rate limited. Waiting {wait}s before retry...")
                time.sleep(wait)
                continue
            raise

def get_llm():
    return get_groq_llm(0.3)

def split_transcript(transcript: str) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 12000,
        chunk_overlap = 300
    )

    return splitter.split_text(transcript)

def summarize(transcript: str) -> str:
    llm = get_llm()

    map_prompt = ChatPromptTemplate.from_messages([
        ("system", "Summarize this portion of a meeting transcript concisely."),
        ("human", "{text}"),
    ])

    map_chain = map_prompt | llm | StrOutputParser()

    chunks = split_transcript(transcript)

    chunk_summaries = []
    for chunk in chunks:
        chunk_summaries.append(call_with_retry(map_chain.invoke, {"text": chunk}))
        time.sleep(3)

    combined = "\n\n".join(chunk_summaries)

    combined_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert meeting summarizer. Combine these partial summaries "
            "into one final professional meeting summary in bullet points.",
        ),
        ("human", "{text}"),
    ])

    combined_chain = combined_prompt | llm | StrOutputParser()

    return call_with_retry(combined_chain.invoke, {"text": combined})

def generate_title(transcipt : str) -> str:
    llm = get_llm()

    

    title_chain = (
        RunnablePassthrough() | RunnableLambda(lambda x:{"text":x}) | 
        ChatPromptTemplate.from_messages([
             (
                "system",
                "Based on the meeting transcript, generate a short professional meeting title "
                "(max 8 words). Only return the title, nothing else.",
            ),
            ("human", "{text}"),
        ])
        | llm
        |StrOutputParser()
    )

    return call_with_retry(title_chain.invoke, transcipt[:2000])




