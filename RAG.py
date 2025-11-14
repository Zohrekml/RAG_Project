from PyPDF2 import PdfReader
from openai import OpenAI
from dotenv import load_dotenv
import os
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
import streamlit as st
import backoff
import openai
from langchain_openai import ChatOpenAI

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=OPENAI_API_KEY, base_url=os.getenv("base_url"))
qdrant = QdrantClient("http://localhost:6333")

def name(pdf):
    name = os.path.splitext(pdf.name)[0]
    return name

#Extract
def extract(pdf):
    reader = PdfReader(pdf)
    chunks = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            chunks.append({"id": i, "text": text})
    return chunks

#Embending
@backoff.on_exception(backoff.expo,
                      (openai.RateLimitError,
                       openai.APIConnectionError,
                       openai.APIError),
                      max_time=60)
def embedding(text):
    response = client.embeddings.create(input=text,
        model="text-embedding-3-small")
    vec = response.data[0].embedding
    vec = np.array(vec, dtype=np.float32)
    return vec

#Qdrant
def Qdrant(chunks, pdf):
    collection_name = name(pdf)
    qdrant.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=1536, distance=Distance.COSINE), )
    points = []
    for chunk in chunks:
        vec = embedding(chunk["text"])
        points.append(PointStruct(id=chunk["id"], vector=vec, payload={"text": chunk["text"]}))
    qdrant.upsert(collection_name=collection_name, points=points)
    return collection_name

#ُSearch
def search(question, name, k=3):
    question= embedding(question)
    hits = qdrant.search(collection_name=name, query_vector=question, limit=k)
    if not hits:
        return "No relevant chunks found.", []
    texts = [hit.payload["text"] for hit in hits]
    return texts, hits


llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://api.metisai.ir/openai/v1",
    temperature=0,)

def answer(question, chunks_text):
    context = "\n\n---\n\n".join(chunks_text)
    prompt = f"""
    You are an intelligent assistant. 
    Use ONLY the information provided below to answer the question. 
    If the answer is not contained in the text, say: "Answer not found in the provided context."
    Question:
    {question}
    Relevant text:
    {context}    """
    response = llm.invoke(prompt)
    return response.content.strip()

#streamlit
st.title("PDF Search")
uploading=st.file_uploader("Upload your file", type=["pdf"])
question =st.text_input("َAsk your Question")
if uploading and question and st.button("Search"):
    with st.spinner("searching..."):
        chunks = extract(uploading)
        collection_name =  Qdrant (chunks, uploading)
        retrieved_texts, hits = search(question, collection_name)
        answer_text = answer(question, retrieved_texts)
        st.subheader("Answer")
        st.write(answer_text)
        st.subheader("Top Source")
        for i, h in enumerate(hits, start=1):
            st.markdown(f"**Chunk {i} (Score: {h.score:.2f})**")
            st.write(h.payload["text"][:1000])
elif not uploading:
    st.info("Please upload a PDF.")
elif not question:
    st.info("Please enter a question.")
