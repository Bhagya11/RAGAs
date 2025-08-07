from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from langchain_core.documents import Document
import pickle

# Load your document
with open("my_documents.txt", "r", encoding="utf-8") as file:
    data = file.read()

# Split into smaller chunks
text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
texts = text_splitter.split_text(data)

# Convert to LangChain documents
documents = [Document(page_content=chunk) for chunk in texts]

# Embedding model
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Create FAISS vector store
vectorstore = FAISS.from_documents(documents, embedding_model)
vectorstore.save_local("vectorstore")

# Save retriever
retriever = vectorstore.as_retriever()
with open("retriever.pkl", "wb") as f:
    pickle.dump(retriever, f)

print("Ingestion and indexing complete.")