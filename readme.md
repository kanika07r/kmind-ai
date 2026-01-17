# 🤖 KMind AI - Chat with Your PDF

A powerful RAG (Retrieval-Augmented Generation) application that lets you chat with your PDF documents using AI. Built with Streamlit, LangChain, and Ollama.

## ✨ Features

- 📄 **PDF Upload & Processing** - Upload any PDF document for instant analysis
- 💬 **Natural Language Chat** - Ask questions about your document in plain English
- 🧠 **Smart Retrieval** - Uses vector embeddings to find relevant context
- 🎨 **Clean UI** - Modern, dark-themed chat interface
- ⚡ **Fast Responses** - Powered by Llama 3.1 via Ollama
- 🔄 **Multi-Document Support** - Easily switch between different PDFs

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **LLM**: Ollama (Llama 3.1)
- **Embeddings**: FastEmbed
- **Vector Store**: Chroma
- **Framework**: LangChain
- **PDF Processing**: PyPDF

## 📋 Prerequisites

Before you begin, ensure you have the following installed:

- Python 3.8 or higher
- Ollama ([Download here](https://ollama.ai/download))

## 🚀 Installation

### 1. Clone or Download the Project

```bash
cd C:\ai_project
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and Start Ollama

Download Ollama from [https://ollama.ai/download](https://ollama.ai/download)

Start the Ollama server:
```bash
ollama serve
```

In a new terminal, pull the Llama 3.1 model:
```bash
ollama pull llama3.1
```

## 🎯 Usage

### 1. Start the Application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

### 2. Upload a PDF

- Click "Browse files" in the sidebar
- Select a PDF document
- Wait for processing (you'll see a success message)

### 3. Start Chatting

- Type your question in the chat input at the bottom
- Press Enter to get AI-powered answers based on your document

### 4. Manage Documents

- **🔄 New Document** - Clear current document and upload a new one
- **🧹 Clear Chat** - Clear chat history but keep the document loaded

## 📁 Project Structure

```
ai_project/
├── app.py                 # Main application file
├── requirements.txt       # Python dependencies
├── README.md             # This file
└── venv/                 # Virtual environment (created during setup)
```

## 🎨 Features in Detail

### PDF Processing
- Automatically extracts text from uploaded PDFs
- Splits content into manageable chunks (1000 characters)
- Creates vector embeddings for semantic search

### Chat Interface
- Clean, modern dark-themed UI
- White text on dark background for chat messages
- Real-time streaming responses
- Conversation history maintained during session

### AI-Powered Responses
- Uses Llama 3.1 for generating answers
- Context-aware responses based on document content
- Retrieves top 5 most relevant chunks for each question

## ⚙️ Configuration

### Change the LLM Model

Edit `app.py` line where LLM is initialized:
```python
llm = OllamaLLM(model="llama3.1", temperature=0.3)
```

Available models (pull with `ollama pull <model>`):
- `llama3.1` (default)
- `llama3.2`
- `mistral`
- `codellama`

### Adjust Chunk Size

Modify the text splitter parameters:
```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,      # Increase for larger chunks
    chunk_overlap=200     # Increase for more context overlap
)
```

### Change Number of Retrieved Chunks

Modify the retriever:
```python
retriever = st.session_state.vector_store.as_retriever(
    search_kwargs={"k": 5}  # Change 5 to your desired number
)
```

## 🐛 Troubleshooting

### "No module named 'langchain.chains'"
- Make sure you've installed all requirements: `pip install -r requirements.txt`
- Delete any `__pycache__` folders and restart

### "Connection Error" or "Ollama not responding"
- Ensure Ollama is running: `ollama serve`
- Check if the model is installed: `ollama list`
- Pull the model if missing: `ollama pull llama3.1`

### "No content extracted from PDF"
- Check if the PDF contains actual text (not just images)
- Try a different PDF file
- Ensure the PDF is not password-protected

### App loads old document
- The database is now in-memory only
- Restart the app completely (Ctrl+C, then run again)
- Click "🔄 New Document" button

## 📝 Requirements

See `requirements.txt` for complete list. Key dependencies:
- streamlit==1.40.2
- langchain==0.3.13
- langchain-ollama==0.2.2
- chromadb==0.5.23
- pypdf==5.1.0

## 🤝 Contributing

Feel free to fork this project and submit pull requests for any improvements!

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Built with [Streamlit](https://streamlit.io/)
- Powered by [Ollama](https://ollama.ai/)
- Uses [LangChain](https://langchain.com/) framework
- Embeddings by [FastEmbed](https://github.com/qdrant/fastembed)

## 📧 Support

If you encounter any issues:
1. Check the troubleshooting section above
2. Make sure all prerequisites are installed
3. Verify Ollama is running and the model is pulled


Made with ❤️ for AI-powered document interaction