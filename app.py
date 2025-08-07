# app.py
import os
import streamlit as st
from huggingface_hub import login
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline
from langchain.chains import RetrievalQA
from ragas.metrics import faithfulness, answer_relevancy, context_recall, context_precision
from ragas import evaluate
from datasets import Dataset

# 🔐 Hugging Face Login
login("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")  # Replace with your token or use os.getenv("HUGGINGFACEHUB_API_TOKEN")

# Load documents
loader = TextLoader("my_documents.txt")
documents = loader.load()

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
texts = text_splitter.split_documents(documents)

# Embeddings
embeddings = HuggingFaceEmbeddings()
vectorstore = FAISS.from_documents(texts, embeddings)
retriever = vectorstore.as_retriever()

# Load LLM
llm_pipeline = pipeline(
    "text-generation",
    model="mistralai/Mistral-7B-Instruct-v0.1",
    max_new_tokens=512,
    do_sample=True,
    temperature=0.7,
)
llm = HuggingFacePipeline(pipeline=llm_pipeline)

# QA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)

# Streamlit UI
st.title("🧠 Local RAG with RAGAS Evaluation")
query = st.text_input("Enter your question")

if query:
    result = qa_chain(query)
    st.write("\n**Answer:**", result['result'])

    # RAGAS Evaluation
    prediction = {
        "question": [query],
        "answer": [result['result']],
        "contexts": [[doc.page_content for doc in result['source_documents']]]
    }
    dataset = Dataset.from_dict(prediction)
    scores = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_precision, context_recall])

    st.subheader("📊 RAGAS Metrics")
    st.write(scores)
