
import streamlit as st
import speech_recognition as sr

from langchain_groq import ChatGroq

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Voice AI Chatbot",
    page_icon="🎙️"
)

# GROQ API KEY
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]

# INITIALIZE LLM
llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model="openai/gpt-oss-120b",
    temperature=0.7
)

# CHATBOT INTERFACE
st.title("🎙️✨ Voice AI Chatbot")
st.write("👋 Speak something and I'll answer you! 💬")

audio = st.audio_input("🎧 Click here and speak", key="voice_input")

if audio:

    st.audio(audio)

    recognizer = sr.Recognizer()

    with sr.AudioFile(audio) as source:
        recorded_audio = recognizer.record(source)

    # SPEECH TO TEXT
    text = recognizer.recognize_google(recorded_audio)

    st.subheader("💬 You said:")
    st.write(text)

    # AI RESPONSE
    response = llm.invoke(text)

    st.subheader("🤖 AI Response:")
    st.write(response.content)
