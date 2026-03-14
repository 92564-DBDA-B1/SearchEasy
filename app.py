import streamlit as st
import os
import requests
import base64
from PIL import Image, ImageOps
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# --- 1. PROFESSIONAL UI CONFIG ---
st.set_page_config(page_title="SearchEasy Pro", layout="wide", page_icon="🔍")

# Inject Custom CSS for Premium UI
st.markdown("""
    <style>
    .stApp { background-color: #0e1117; }
    section[data-testid="stSidebar"] {
        background-color: #161b22 !important;
        border-right: 1px solid #30363d;
    }
    .stButton>button {
        border-radius: 8px;
        width: 100%;
        background-color: #21262d;
        color: white;
        border: 1px solid #30363d;
        transition: 0.3s;
    }
    .stButton>button:hover {
        border-color: #00d4ff;
        color: #00d4ff;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. HELPERS ---
def display_pdf(file_path):
    """Encodes the PDF into base64 and displays it in an iframe with better browser support."""
    with open(file_path, "rb") as f:
        base64_pdf = base64.b64encode(f.read()).decode('utf-8')
    
    # Updated HTML: Using <embed> inside <iframe> for better rendering compatibility
    pdf_display = f'''
        <iframe src="data:application/pdf;base64,{base64_pdf}#toolbar=0&navpanes=0&scrollbar=0" 
        width="100%" height="850" style="border:none;">
        <embed src="data:application/pdf;base64,{base64_pdf}" type="application/pdf" width="100%" height="850px" />
        </iframe>
    '''
    st.markdown(pdf_display, unsafe_allow_html=True)

def check_ollama():
    try: return requests.get("http://localhost:11434").status_code == 200
    except: return False

# --- 3. SESSION STATE ---
if "messages" not in st.session_state: st.session_state.messages = []
if "vectors" not in st.session_state: st.session_state.vectors = None
if "current_pdf" not in st.session_state: st.session_state.current_pdf = None

# --- 4. SIDEBAR ---
with st.sidebar:
    if os.path.exists("logo.png"):
        logo_img = Image.open("logo.png")
        if logo_img.mode == 'RGBA':
            r, g, b, a = logo_img.split()
            rgb_img = Image.merge('RGB', (r, g, b))
            inverted_image = ImageOps.invert(rgb_img)
            r2, g2, b2 = inverted_image.split()
            final_logo = Image.merge('RGBA', (r2, g2, b2, a))
        else:
            final_logo = ImageOps.invert(logo_img)
        st.image(final_logo, use_container_width=True)
    else:
        st.title("🔍 SearchEasy")

    st.markdown("---")
    
    if check_ollama():
        st.success("🟢 Engine: Online")
    else:
        st.error("🔴 Engine: Offline")

    st.header("📂 Upload Center")
    uploaded_file = st.file_uploader("Drop PDF here", type="pdf", label_visibility="collapsed")
    
    if st.button("🚀 Process & View") and uploaded_file:
        with st.status("Deep Indexing...", expanded=False):
            if not os.path.exists("data"): os.makedirs("data")
            filepath = os.path.join("data", uploaded_file.name)
            with open(filepath, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            st.session_state.current_pdf = filepath
            
            # --- HIGH INFO RETRIEVAL CONFIG ---
            loader = PyPDFLoader(filepath)
            docs = loader.load()
            # Larger chunks to keep technical context (Kafka/Spark) intact
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)
            final_docs = text_splitter.split_documents(docs)
            
            embeddings = OllamaEmbeddings(model="nomic-embed-text")
            st.session_state.vectors = Chroma.from_documents(
                final_docs, embeddings, persist_directory="./chroma_db"
            )
        st.toast("Ready for exhaustive search!", icon="✅")

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# --- 5. MAIN LAYOUT: TWO COLUMNS ---
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("💬 SearchEasy Assistant")
    
    chat_box = st.container(height=650)
    with chat_box:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    if user_input := st.chat_input("Ask a highly detailed question..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with chat_box:
            with st.chat_message("user"):
                st.markdown(user_input)

            if st.session_state.vectors:
                with st.chat_message("assistant"):
                    with st.spinner("Extracting all available info..."):
                        llm = ChatOllama(model="llama3.1", temperature=0.1)
                        
                        # --- EXHAUSTIVE PROMPT ---
                        prompt = ChatPromptTemplate.from_template("""
                        You are a high-density information retrieval assistant. 
                        Extract EVERY relevant detail and technical fact from the context.

                        Rules:
                        1. Provide a COMPREHENSIVE, long-form response. 
                        2. Include lists, steps, and technical specs found in the text.
                        3. Do NOT mention "Large Language Models" or "AI" unless present in the text.
                        4. If information is across multiple pages, combine it all.

                        Context: {context}
                        Question: {input}
                        Answer:""")

                        # --- HIGH-K RETRIEVER ---
                        # Look at 15 snippets (approx 22,500 characters)
                        retriever = st.session_state.vectors.as_retriever(search_kwargs={"k": 15})
                        
                        document_chain = create_stuff_documents_chain(llm, prompt)
                        retrieval_chain = create_retrieval_chain(retriever, document_chain)
                        
                        response = retrieval_chain.invoke({"input": user_input})
                        answer = response["answer"]
                        
                        st.markdown(answer)
                        st.session_state.messages.append({"role": "assistant", "content": answer})
            else:
                st.info("Upload a PDF to begin.")

with col2:
    st.subheader("📄 Document Viewer")
    if st.session_state.current_pdf:
        display_pdf(st.session_state.current_pdf)
    else:
        st.info("The document will render here once processed.")