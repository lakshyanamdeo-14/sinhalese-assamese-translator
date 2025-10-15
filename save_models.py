# app.py
import streamlit as st
import argostranslate.package
import argostranslate.translate
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import torch

# -------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------
# Define language codes and model paths for translation and rephrasing.

# ArgosTranslate language codes
LANG_CODES = {
    "Nepali": ("ne", "en"),
    "Sinhalese": ("si", "en"),
}

# Local model name for paraphrasing / poetic rephrasing
# (first run downloads it once, then works fully offline)
PARAPHRASE_MODEL = "tuner007/pegasus_paraphrase"

# -------------------------------------------------------
# INITIALIZE COMPONENTS
# -------------------------------------------------------
# Cache resources for Argos Translate and Hugging Face models.

@st.cache_resource
def load_argos_packages():
    """Loads installed Argos Translate language pairs."""
    available_languages = argostranslate.translate.get_installed_languages()
    return available_languages

@st.cache_resource
def load_paraphraser():
    """Loads Hugging Face paraphrasing model."""
    tokenizer = AutoTokenizer.from_pretrained(PARAPHRASE_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(PARAPHRASE_MODEL)
    paraphraser = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        device=0 if torch.cuda.is_available() else -1
    )
    return paraphraser

# -------------------------------------------------------
# TRANSLATION & REPHRASING FUNCTIONS
# -------------------------------------------------------
# Functions to handle translation and poetic rephrasing.

def translate_text_argos(text: str, src_lang: str, tgt_lang: str) -> str:
    available_languages = load_argos_packages()
    src = next((lang for lang in available_languages if lang.code == src_lang), None)
    tgt = next((lang for lang in available_languages if lang.code == tgt_lang), None)

    if not src or not tgt:
        raise ValueError(f"Language pack not installed for {src_lang}->{tgt_lang}.")
    
    translation = src.get_translation(tgt)
    return translation.translate(text)

def rephrase_text_local(paraphraser, text: str) -> str:
    """Rephrases text using a local paraphrasing model."""
    prompt = f"Paraphrase the following text while preserving its poetic meaning and imagery:\n{text}"
    result = paraphraser(prompt, max_length=200, num_return_sequences=1, temperature=0.9)
    return result[0]["generated_text"].strip()

# -------------------------------------------------------
# STREAMLIT UI
# -------------------------------------------------------
# Streamlit interface for user interaction.

st.set_page_config(
    page_title="Offline Nepali/Sinhalese → English Poetic Translator",
    layout="centered"
)

st.title("📖 Offline Nepali / Sinhalese → English Translator + Poetic Rephraser")
st.markdown("""
This app runs fully **offline** — no APIs, no internet.  
It uses:
- 🈶 **Argos Translate** for translation  
- 🧠 **Local Pegasus Transformer** for poetic rephrasing  
""")

# Input text
input_text = st.text_area("Enter Nepali or Sinhalese text here:", height=200)

# Language selection
language = st.radio("Select Source Language:", ["Nepali", "Sinhalese"])

# Buttons
col1, col2 = st.columns([1, 1])
translate_btn = col1.button("🔤 Translate to English")
clear_btn = col2.button("🧹 Clear")

if clear_btn:
    st.experimental_rerun()

if translate_btn:
    if not input_text.strip():
        st.warning("Please enter text to translate.")
    else:
        src_lang, tgt_lang = LANG_CODES[language]

        with st.spinner("Translating..."):
            try:
                translated = translate_text_argos(input_text, src_lang, tgt_lang)
                st.subheader("Step 1 — Translated English (Raw)")
                st.write(translated)
            except Exception as e:
                st.error(f"Translation error: {e}")
                st.stop()

        with st.spinner("Rephrasing poetically..."):
            try:
                paraphraser = load_paraphraser()
                rephrased = rephrase_text_local(paraphraser, translated)
                st.subheader("Step 2 — Poetic English Rephrasing")
                st.write(rephrased)
            except Exception as e:
                st.error(f"Rephrasing failed: {e}")
                st.stop()

st.markdown("---")
st.caption("💡 Tip: For offline translation, make sure ArgosTranslate language models are installed (Nepali→English, Sinhalese→English).")
