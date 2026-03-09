import streamlit as st
import pandas as pd
import numpy as np
import faiss
import time
from sentence_transformers import SentenceTransformer

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(page_title="MLBot", page_icon="🤖", layout="centered")

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("🤖 MLBot Sidebar")
st.sidebar.markdown("""
Welcome to **MLBot**, your friendly Machine Learning assistant!  

**Features:**  
- Ask any ML question  
- Get instant answers  
- Learn new concepts  
""")

# Portfolio Button
st.sidebar.markdown("### 🌐 My Portfolio")
st.sidebar.link_button("Visit Portfolio 🚀", "https://mayanksharma-ds.github.io/")

# -----------------------------
# Main Title
# -----------------------------
st.title("🤖 MLBot")
st.caption("Your friendly Machine Learning assistant | Built by Mayank Sharma")

# -----------------------------
# Load Data
# -----------------------------
@st.cache_data
def load_data():
    data = pd.read_csv("MLBot_dataset.csv", encoding="latin1")
    data["Questions"] = data["Questions"].str.strip()
    data["Answers"] = data["Answers"].str.strip()
    return data["Questions"].tolist(), data["Answers"].tolist()

Questions, Answers = load_data()

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# -----------------------------
# Create FAISS Index
# -----------------------------
@st.cache_resource
def create_index():
    embeddings = model.encode(Questions)
    dim = embeddings.shape[1]

    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))

    return index

index = create_index()

# -----------------------------
# Chatbot Function
# -----------------------------
def chatbot(query):

    query_embedding = model.encode([query])
    D, I = index.search(query_embedding, k=1)

    similarity_score = D[0][0]

    if similarity_score > 1.5:
        return "Hmm 🤔 I'm not sure about that yet, but I'll definitely try to learn about it!"

    return Answers[I[0][0]]

# -----------------------------
# Typing Animation Function
# -----------------------------
def stream_response(response):

    message_placeholder = st.empty()
    full_response = ""

    for word in response.split():
        full_response += word + " "
        message_placeholder.markdown(full_response + "▌")
        time.sleep(0.10)

    message_placeholder.markdown(full_response)

# -----------------------------
# Session State Initialization
# -----------------------------
if "name" not in st.session_state:
    st.session_state.name = None

if "messages" not in st.session_state:
    st.session_state.messages = []

# -----------------------------
# Initial Greeting
# -----------------------------
if not st.session_state.messages:

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": "Hi! I'm **MLBot**, your Machine Learning assistant.\n\nWhat's your name?"
        }
    )

# -----------------------------
# Display Messages
# -----------------------------
for i, msg in enumerate(st.session_state.messages):

    with st.chat_message(msg["role"]):

        # animate only the first greeting
        if i == 0 and msg["role"] == "assistant":
            stream_response(msg["content"])
        else:
            st.markdown(msg["content"])

# -----------------------------
# Get User Input
# -----------------------------
user_input = st.chat_input("Type your message here...")

if user_input:

    # Show user message
    st.chat_message("user").markdown(user_input)

    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    # Determine bot response
    if st.session_state.name is None:

        st.session_state.name = user_input

        bot_response = f"Nice to meet you, {st.session_state.name}! 😊 You can ask me anything about Machine Learning now."

    else:

        bot_response = chatbot(user_input)

    # Assistant response with typing animation
    with st.chat_message("assistant"):
        stream_response(bot_response)

    st.session_state.messages.append(
        {"role": "assistant", "content": bot_response}
    )