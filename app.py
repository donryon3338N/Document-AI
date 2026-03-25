# ==============================
# 📦 CLEAN INSTALL (FIX VERSION CONFLICT)
# ==============================
!pip uninstall -y transformers torch -q

!pip install -q \
langchain \
langchain-community \
langchain-text-splitters \
faiss-cpu \
pypdf \
sentence-transformers \
transformers \
torch \
langchain-huggingface

# ==============================
# 🔄 IMPORTS
# ==============================
from google.colab import files
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings # Updated import
from transformers import pipeline

# ==============================
# 📄 UPLOAD PDF
# ==============================
uploaded = files.upload()
pdf_file = list(uploaded.keys())[0]

print(f"Uploaded file: {pdf_file}")

# ==============================
# 📥 LOAD PDF
# ==============================
loader = PyPDFLoader(pdf_file)
documents = loader.load()
print("Total pages:", len(documents))

# ==============================
# ✂️ SPLIT TEXT
# ==============================
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
texts = splitter.split_documents(documents)
print("Total chunks:", len(texts))

# ==============================
# 🧠 EMBEDDINGS
# ==============================
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ==============================
# 🗄️ VECTOR DB
# ==============================
db = FAISS.from_documents(texts, embeddings)
print("Vector DB ready ✅")

# ==============================
# 🤖 LOAD MODEL (STABLE)
# ==============================
qa_pipeline = pipeline(
    "text-generation",   # Changed from 'text2text-generation' to 'text-generation'
    model="google/flan-t5-small"
)

print("Model loaded ✅")

# ==============================
# 💬 CHAT LOOP
# ==============================
print("\n💬 Ask questions from your PDF (type 'exit' to stop)\n")

while True:
    query = input("👉 Your Question: ")

    if query.lower() == "exit":
        print("👋 Exiting...")
        break

    docs = db.similarity_search(query, k=3)
    context = " ".join([doc.page_content for doc in docs])

    prompt = f"""
    Answer based only on the context.

    Context:
    {context}

    Question:
    {query}
    """

    result = qa_pipeline(prompt, max_length=256)
    answer = result[0]['generated_text']

    print("\n💡 Answer:\n", answer)
