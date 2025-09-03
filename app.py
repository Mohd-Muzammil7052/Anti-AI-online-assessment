import streamlit as st
from langchain_groq import ChatGroq
import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
import tempfile

load_dotenv()

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="wide")
st.title("🤖 PDF Q&A Chatbot")
st.write("Ask questions based on the content of a PDF!")


st.sidebar.header("Settings")
uploaded_pdf = st.sidebar.file_uploader("Upload a PDF:", type=["pdf"])

if st.sidebar.button("Load PDF") and uploaded_pdf:
    with st.spinner("🔎 Loading and processing PDF..."):
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_pdf.read())
            tmp_path = tmp_file.name
        
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
        docs = splitter.split_documents(documents)

        os.environ["TRANSFORMERS_NO_TF"] = "1"   # disable TensorFlow usage in HF
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

        vector_store = FAISS.from_documents(docs, embedding=embeddings)

        vector_store.save_local("faiss_index")

        # Save retriever to session state
        st.session_state.retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 2, "lambda_mult": 0.5}  # reduced k to save memory
        )
        st.success("✅ PDF loaded and indexed!")

if "model" not in st.session_state:
    st.session_state.model = ChatGroq(
        model="llama-3.1-8b-instant",   # smaller + faster than 17B
        temperature=0.5,
        max_tokens=512,
    )

qa_prompt = PromptTemplate(
    template="""
You are a helpful assistant that answers questions based on a PDF.

Conversation so far:
{history}

Here is the PDF text (retrieved context):
----------------
{context}
----------------

Now, using ONLY the PDF text above:
Q: {question}
A:""",
    input_variables=["history", "context", "question"]
)

if "messages" not in st.session_state:
    st.session_state.messages = []

query = st.chat_input("Ask a question about the PDF...", key="chat_input")

if query:
    if query.lower() == "exit":
        st.write("Thank you, see you soon 👋")
        st.stop()

    if "retriever" in st.session_state:

        st.session_state.messages.append({"role": "user", "content": query})

        history_context = "\n".join(
            [f"{m['role'].capitalize()}: {m['content']}" for m in st.session_state.messages[-3:]]
        )

        results = st.session_state.retriever.invoke(query)
        docs_context = "\n".join([doc.page_content for doc in results])

        formatted_prompt = qa_prompt.format(
            history=history_context,
            context=docs_context if docs_context.strip() else "No relevant text found.",
            question=query
        )

        ans = st.session_state.model.invoke(formatted_prompt)
        response = ans.content

        st.session_state.messages.append({"role": "assistant", "content": response})
    else:
        st.info("Please upload a PDF first from the sidebar.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
