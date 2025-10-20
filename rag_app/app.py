import os
import random
import time

import streamlit as st
from constants import header_emojis, input_placeholders
from core import build_promt
from db import DB
from dotenv import load_dotenv
from llm_client import LlmClient
from retriaval import Retreival


def response_generator(response):
    for word in response.split():
        yield word + " "
        time.sleep(0.05)

def process_feedback(index):
    st.toast("Your feedback was saved.", icon="✅")
    st.session_state.history[index]["feedback"] = st.session_state[f"fb_{index}"]

    service_db.add_feedback(
        query=st.session_state.history[index-1]['content'],
        response=st.session_state.history[index]['content'],
        positive=st.session_state.history[index]['feedback'],
        context=st.session_state.history[index]['context'],
    )


@st.cache_resource
def get_service_db():
    return DB(os.getenv("MONGO_DB"))

@st.cache_resource
def get_retrival_db():
    return Retreival(os.getenv("QANDRANT_URL"), os.getenv("COLLECTION_NAME"))


def load_history():
    for idx, message in enumerate(st.session_state.history):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message["role"] == "assistant" and idx != 0:
                feedback = message.get("feedback", None)
                st.session_state[f"fb_{idx}"] = feedback
                st.feedback(
                    "thumbs",
                    key=f"fb_{idx}",
                    disabled=idx is not None,
                    on_change=process_feedback,
                    args=[idx],
                )


def init_state():
    if "history" not in st.session_state:
        st.session_state.history = [
            {"role": "assistant", "content": "What can I do for you?"}
        ]

    if "chat_placeholder" not in st.session_state:
        st.session_state.chat_placeholder = random.choice(input_placeholders)

    if "llm_client" not in st.session_state:
        st.session_state.llm_client = LlmClient(
            api_key=os.getenv("OPENAI_API_KEY"),
            url=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1"),
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        )


load_dotenv()
init_state()

llm_client = st.session_state.llm_client
service_db = get_service_db()
retrival_db = get_retrival_db()

st.set_page_config(
    page_title="Cooking assistant", page_icon=random.choice(header_emojis)
)
st.title("Your (worst) personal cooking adviser")

load_history()

if prompt := st.chat_input(st.session_state.chat_placeholder):
    with st.chat_message("user"):
        st.write(prompt)

    st.session_state.history.append({"role": "user", "content": prompt})

    context = None
    with st.spinner("Thinking ..."):
        context = retrival_db.search(prompt)
        full_promt = build_promt(prompt, context)
        response_stream = llm_client.ask(full_promt)

    with st.chat_message("assistant"):
        response = st.write_stream(response_generator(response_stream))
        st.divider()
        st.feedback(
            "thumbs",
            key=f"fb_{len(st.session_state.history)}",
            on_change=process_feedback,
            args=[len(st.session_state.history)],
        )

        st.session_state.history.append({"role": "assistant", "content": response})
        st.session_state.history[len(st.session_state.history)-1]["context"] = [x.payload for x in context]
