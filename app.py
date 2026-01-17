import streamlit as st
import os
import tempfile
import nltk
from textblob import TextBlob

#nlp_setup
@st.cache_resource
def setup_nlp():
    """Download required NLTK data"""
    try:
        nltk.data.find('corpora/wordnet.zip')
    except LookupError:
        nltk.download('wordnet', quiet=True)
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
    except Exception as e:
        st.warning(f"NLTK setup warning: {e}")

setup_nlp()

#imports
try:
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_community.embeddings import FastEmbedEmbeddings
    from langchain_ollama import OllamaLLM
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_chroma import Chroma
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnablePassthrough
except ImportError as e:
    st.error(f"❌ Missing dependency: {e}")
    st.info("""
    Install required packages:
```
    pip install langchain langchain-community langchain-ollama langchain-chroma langchain-text-splitters textblob nltk pypdf
```
    """)
    st.stop()

#configs
st.set_page_config(page_title="KMind AI", layout="wide", page_icon="🤖")
st.markdown("""
<style>
    .stChatMessage { 
        background-color: #2b2b2b; 
        border-radius: 10px; 
        padding: 10px;
        margin: 5px 0;
    }
    .block-container {
        padding-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)

#state init
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "doc_loaded" not in st.session_state:
    st.session_state.doc_loaded = False

#helper functions
def fix_spelling(text):
    """Auto-correct spelling mistakes"""
    try:
        blob = TextBlob(text)
        return str(blob.correct())
    except Exception as e:
        st.warning(f"Spell check error: {e}")
        return text

def format_docs(docs):
    """Format retrieved documents for context"""
    return "\n\n".join(doc.page_content for doc in docs)

def load_pdf(uploaded_file):
    """Load and process PDF into vector store"""
    tmp_path = None
    try:
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name

        # Load PDF
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        
        if not docs:
            raise ValueError("No content extracted from PDF")

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(docs)
        
        # Create embeddings and vector store
        embeddings = FastEmbedEmbeddings()
        vector_store = Chroma.from_documents(
            documents=chunks, 
            embedding=embeddings,
            persist_directory="./chroma_db"
        )
        
        # Cleanup
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
        
        return vector_store, len(chunks)
    
    except Exception as e:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise e

# sidebar
with st.sidebar:
    st.header("📂 Document Hub")
    
    uploaded_file = st.file_uploader("Upload a PDF", type="pdf", key="pdf_uploader")
    
    if uploaded_file and not st.session_state.doc_loaded:
        with st.spinner("🧠 Analyzing Document..."):
            try:
                vector_store, num_chunks = load_pdf(uploaded_file)
                st.session_state.vector_store = vector_store
                st.session_state.doc_loaded = True
                st.success(f"✅ Loaded {num_chunks} chunks from document!")
            except Exception as e:
                st.error(f"❌ Error loading PDF: {str(e)}")
                st.session_state.vector_store = None
                st.session_state.doc_loaded = False

    if st.session_state.doc_loaded:
        st.info("📄 Document loaded and ready!")
        
        if st.button("🔄 Upload New Document"):
            st.session_state.vector_store = None
            st.session_state.doc_loaded = False
            st.session_state.messages = []
            st.rerun()

    if st.button("🧹 Clear Chat History"):
        st.session_state.messages = []
        st.rerun()
    
    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    auto_correct = st.checkbox("Auto-correct spelling", value=True)
    show_sources = st.checkbox("Show source context", value=False)
    
    st.markdown("---")
    st.markdown("### 📋 Instructions")
    st.markdown("""
    1. Upload a PDF document
    2. Wait for processing
    3. Ask questions about the content
    4. Get AI-powered answers!
    """)

# main chat interface
st.title("🤖 KMind AI - Chat with Your PDF")
st.caption("Ask questions about your uploaded document")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about your document..."):
    # Check if document is loaded
    if not st.session_state.doc_loaded or st.session_state.vector_store is None:
        st.warning("⚠️ Please upload a PDF first!")
        st.stop()

    # Add user message to chat
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate assistant response
    with st.chat_message("assistant"):
        with st.spinner("🤔 Thinking..."):
            try:
                # Auto-correct if enabled
                corrected_text = prompt
                if auto_correct:
                    corrected_text = fix_spelling(prompt)
                    if corrected_text.lower() != prompt.lower():
                        st.info(f"✨ Auto-corrected: '{prompt}' → '{corrected_text}'")

                # Initialize LLM
                llm = OllamaLLM(model="llama3.1", temperature=0.3)
                
                # Setup retriever
                retriever = st.session_state.vector_store.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": 5}
                )

                # Create RAG prompt template
                template = """You are a helpful assistant answering questions based on the provided document context.
Use the following context to answer the question. If you cannot find the answer in the context, say "I cannot find this information in the document."

Context: {context}

Question: {question}

Answer:"""

                prompt_template = ChatPromptTemplate.from_template(template)

                # Create RAG chain using LCEL (LangChain Expression Language)
                rag_chain = (
                    {"context": retriever | format_docs, "question": RunnablePassthrough()}
                    | prompt_template
                    | llm
                    | StrOutputParser()
                )

                # Get response
                answer = rag_chain.invoke(corrected_text)
                
                # Display answer
                st.markdown(answer)
                
                # Show sources if enabled
                if show_sources:
                    source_docs = retriever.invoke(corrected_text)
                    if source_docs:
                        with st.expander("📚 Source Context"):
                            for i, doc in enumerate(source_docs[:3]):
                                st.markdown(f"**Source {i+1}:**")
                                st.text(doc.page_content[:300] + "...")
                
                # Add to chat history
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": answer
                })
                
            except Exception as e:
                error_msg = f"❌ Error: {str(e)}"
                st.error(error_msg)
                
                # Show detailed error for debugging
                with st.expander("🔍 Error Details"):
                    st.code(str(e))
                    st.markdown("**Common fixes:**")
                    st.markdown("- Make sure Ollama is running: `ollama serve`")
                    st.markdown("- Make sure llama3.1 is installed: `ollama pull llama3.1`")
                    st.markdown("- Check if all dependencies are installed")
                
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "I encountered an error. Please check the error details above."
                })