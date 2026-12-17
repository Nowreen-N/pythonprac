# Mobile Repair Chatbot 📱

An AI-powered customer support chatbot built using Python, Streamlit, LangChain, Groq LLM, and Retrieval Augmented Generation (RAG).

## Features
- Answers mobile repair-related questions.
- Retrieves information from PDF documents.
- Maintains conversation history.
- Answers follow-up questions.
- Supports multiple customer sessions using customer IDs.

## Technologies Used
- Python 3.12
- Streamlit
- LangChain
- Groq LLM
- Hugging Face Embeddings
- Chroma Vector Database
- RAG

## Project Files
- `cpy.py` – Main chatbot application.
- `requirement.txt` – Python dependencies.

## How to Run

Install dependencies:

`pip install -r requirement.txt`

Configure your Groq API key in `.streamlit/secrets.toml`.

Run the application:

`streamlit run cpy.py`
