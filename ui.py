import streamlit as st
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import torch
import os

# -------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------
# Define paths to local models and language codes.

# Update paths to your local models
M2M_MODEL_PATH = r"C:\Users\KIIT0001\Desktop\PYCHARM PROJECTS\SINHALESE TRANSALTOR\models\m2m100_model"
T5_MODEL_PATH = r"C:\Users\KIIT0001\Desktop\PYCHARM PROJECTS\SINHALESE TRANSALTOR\models\t5_paraphraser"

LANG_CODES = {
    "Nepali": "ne",
    "Sinhalese": "si",
}

# -------------------------------------------------------
# INITIALIZATION
# -------------------------------------------------------
# Cache resources for translation and paraphrasing models.

@st.cache_resource
def load_translation_model():
    tokenizer = M2M100Tokenizer.from_pretrained(M2M_MODEL_PATH, local_files_only=True)
    model = M2M100ForConditionalGeneration.from_pretrained(M2M_MODEL_PATH, local_files_only=True)
    return tokenizer, model

@st.cache_resource
def load_paraphraser_model():
    tokenizer = AutoTokenizer.from_pretrained(T5_MODEL_PATH, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(T5_MODEL_PATH, local_files_only=True)
    paraphraser = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        device=0 if torch.cuda.is_available() else -1
    )
    return paraphraser

# -------------------------------------------------------
# TRANSLATION FUNCTION
# -------------------------------------------------------
# Function to handle translation using the M2M100 model.

def translate_text(text: str, lang_code: str, tokenizer, model) -> str:
    tokenizer.src_lang = lang_code
    encoded = tokenizer(text, return_tensors="pt")
    generated_tokens = model.generate(**encoded, forced_bos_token_id=tokenizer.get_lang_id("en"))
    translated = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
    return translated[0]

# -------------------------------------------------------
# REPHRASING FUNCTION
# -------------------------------------------------------
# Function to handle poetic rephrasing using the T5 model.

def rephrase_text(text: str, paraphraser) -> str:
    prompt = f"Paraphrase poetically: {text}"
    out = paraphraser(prompt, max_length=200, num_return_sequences=1, temperature=0.9)
    return out[0]["generated_text"].strip()

# -------------------------------------------------------
# STREAMLIT UI
# -------------------------------------------------------
# Streamlit interface for user interaction.

st.set_page_config(page_title="Offline Translator", layout="centered")
st.title("📖 Offline Nepali / Sinhalese → English Translator")
st.caption("✨ Uses local M2M100 model for translation and local T5 model for poetic rephrasing — fully offline No Internet Needed .")

# User Input
input_text = st.text_area("✍️ Enter Nepali or Sinhalese text here:", height=200)
language = st.radio("🌐 Choose Source Language:", ["Nepali", "Sinhalese"])
mode = st.radio("🪄 Output Mode:", ["Literal Translation", "Poetic Rephrasing"])

col1, col2 = st.columns([1, 1])
translate_btn = col1.button("🔤 Translate")
clear_btn = col2.button("🧹 Clear")

if clear_btn:
    st.experimental_rerun()

if translate_btn:
    if not input_text.strip():
        st.warning("Please enter text first.")
    else:
        with st.spinner("Loading translation model..."):
            tokenizer, trans_model = load_translation_model()
        with st.spinner("Translating..."):
            translated = translate_text(input_text, LANG_CODES[language], tokenizer, trans_model)
            st.subheader("Step 1 — English Translation")
            st.write(translated)

        if mode == "Poetic Rephrasing":
            with st.spinner("Loading paraphraser..."):
                paraphraser = load_paraphraser_model()
            with st.spinner("Rephrasing poetically..."):
                rephrased = rephrase_text(translated, paraphraser)
                st.subheader("Step 2 — Poetic Rephrasing")
                st.write(rephrased)

st.markdown("---")
# st.caption("💡 This app uses M2M100 + T5 models from your local folder — no internet or API required.")
