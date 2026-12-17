
# IMPORTS

import streamlit as st

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
from langchain_chroma import Chroma

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory


# 2. GROQ LLM CONFIGURATION

GROQ_API_KEY = st.secrets["GROQ_API_KEY"]

llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model="openai/gpt-oss-120b",
    temperature=0.7
)


# 3. LOAD PDF DOCUMENT

# 3. LOAD PDF DOCUMENT

from pathlib import Path

pdf_path = Path(__file__).parent / "mobile_phone_repair_shop.pdf"

loader = PyPDFLoader(str(pdf_path))

pages = loader.load()


# 4. TEXT SPLITTING

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(pages)


# 5. CREATE EMBEDDINGS

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# 6. CREATE VECTOR DATABASE

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings
)


# 7. CREATE RETRIEVER

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)


# 8. CREATE CHAT PROMPT

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", """
        You are a helpful customer support chatbot for a mobile phone repair shop.

        Use the following context to answer customer questions:
        {context}

        Instructions:
        1. Understand the customer's mobile repair issue.
        2. Answer questions about repair services, prices and timings.
        3. Remember previous messages in the same conversation.
        4. Answer follow-up questions without asking customers to repeat information.
        5. If information is not available in the context, politely say that you need to confirm it with the shop.
        6. Give simple and friendly answers.
        """),

        MessagesPlaceholder(variable_name="chat_history"),

        ("human", "{question}")
    ]
)


# 9. OUTPUT PARSER

parser = StrOutputParser()


# 10. CREATE CHAT CHAIN

chain = prompt | llm | parser


# 11. CHAT HISTORY MANAGEMENT

chat_his = {}


def get_session_history(session_id: str):

    if session_id not in chat_his:
        chat_his[session_id] = InMemoryChatMessageHistory()

    return chat_his[session_id]


# 12. RAG + CHAT HISTORY

chatbot = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="chat_history"
)


# 13. CHATBOT FUNCTION

def cust_support(session_id, question):

    relevant_docs = retriever.invoke(question)

    context = "\n".join(
        doc.page_content for doc in relevant_docs
    )

    response = chatbot.invoke(
        {
            "question": question,
            "context": context
        },
        config={
            "configurable": {
                "session_id": session_id
            }
        }
    )

    return response


# 14. STREAMLIT UI

st.set_page_config(
    page_title="Mobile Repair Chatbot",
    page_icon="📱",
    layout="centered"
)

st.title("📱 Mobile Repair Chatbot")
st.write("Welcome! How can I help you today?")


# 15. CUSTOMER ID

customer_id = st.text_input(
    "Enter Customer ID",
    value="customer_1"
)


# 16. CHAT INTERFACE

if "history" not in st.session_state:
    st.session_state["history"] = []


for msg in st.session_state["history"]:

    with st.chat_message(msg["role"]):
        st.write(msg["content"])


user_text = st.chat_input("Type your message...")


if user_text and customer_id:

    st.session_state["history"].append(
        {"role": "user", "content": user_text}
    )

    with st.chat_message("user"):
        st.write(user_text)

    response = cust_support(customer_id, user_text)

    st.session_state["history"].append(
        {"role": "assistant", "content": response}
    )

    with st.chat_message("assistant"):
        st.write(response)
