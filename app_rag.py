import os
import io
import re
import streamlit as st
from typing import List, Dict, Tuple, Optional

from dotenv import load_dotenv
load_dotenv()

import srt
from datetime import timedelta

# Replace with your chosen providers/wrappers
from openai import OpenAI

# FAISS + embeddings (LangChain wrappers)
# pip install faiss-cpu langchain-community langchain-openai tiktoken
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

# ------------- Config -------------
SUPPORTED_LANGUAGES = {
    "Spanish (es)": "es",
    "German (de)": "de",
    "Japanese (ja)": "ja",
    "French (fr)": "fr",
    "Hindi (hi)": "hi",
}

DEFAULT_STYLE = "Neutral, clear, and faithful to the source. Preserve meaning precisely."

# >>> for Q&A: initialize session storage for translations and QA indexes
if "translations" not in st.session_state:
    st.session_state["translations"] = {}  # { lang_code: {"text": str, "srt": Optional[str]} }
# >>> for Q&A
if "qa_indexes" not in st.session_state:
    st.session_state["qa_indexes"] = {}  # { lang_code: FAISS vector store }

# >> Transcript summary and sentiment
# Store a single, global summary/sentiment extracted from the ORIGINAL transcript input
if "global_summary" not in st.session_state:
    st.session_state["global_summary"] = {
        "hcp_name": "",
        "rep_name": "",
        "products_discussed": "",
        "hcp_sentiment": "",
        "summary": ""
    }

# Q&A in Global Langauge: hold the original transcript text and an index for global Q&A
if "original_transcript_text" not in st.session_state:  # Q&A in Global Langauge
    st.session_state["original_transcript_text"] = ""   # Q&A in Global Langauge
if "global_qa_index" not in st.session_state:          # Q&A in Global Langauge
    st.session_state["global_qa_index"] = None         # Q&A in Global Langauge

# # >>> Summary and Sentiment
# if "extracted_details" not in st.session_state:
#     st.session_state["extracted_details"] = {}  # { lang_code: dict with extracted fields }

# ------------- Utilities -------------

def detect_filetype(filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".srt"):
        return "srt"
    elif lower.endswith(".vtt"):
        return "vtt"  # optional: implement vtt
    elif lower.endswith(".txt"):
        return "txt"
    else:
        return "txt"  # fallback treat as text

def read_uploaded_file(uploaded_file) -> str:
    content = uploaded_file.getvalue().decode("utf-8", errors="ignore")
    return content

def parse_srt(content: str) -> List[srt.Subtitle]:
    return list(srt.parse(content))

def srt_to_text_blocks(subs: List[srt.Subtitle]) -> List[Tuple[str, Tuple[int,int,int]]]:
    # returns list of (text, (index, start_ms, end_ms))
    blocks = []
    for idx, sub in enumerate(subs, start=1):
        text = sub.content
        start_ms = int(sub.start.total_seconds() * 1000)
        end_ms = int(sub.end.total_seconds() * 1000)
        blocks.append((text, (idx, start_ms, end_ms)))
    return blocks

def srt_to_plain_text(subs: List[srt.Subtitle]) -> str:
    # >> Transcript summary and sentiment: build plain text from original SRT (for global extraction)
    lines = []
    for sub in subs:
        # Keep speaker tags if present; otherwise just content
        lines.append(sub.content.strip())
    return "\n".join(lines)

def text_to_blocks(text: str, max_chars=800) -> List[str]:
    # naive splitter by paragraphs, then chunk
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks = []
    for p in paras:
        if len(p) <= max_chars:
            chunks.append(p)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", p)
            cur = ""
            for s in sentences:
                if len(cur) + len(s) + 1 <= max_chars:
                    cur = f"{cur} {s}".strip()
                else:
                    if cur:
                        chunks.append(cur)
                    cur = s
            if cur:
                chunks.append(cur)
    return chunks

def ms_to_srt_time(ms: int) -> timedelta:
    return timedelta(milliseconds=ms)

def build_system_prompt(style: str) -> str:
    return f"""
You are a professional translator. Your goals:
- Translate the source text accurately into the target language.
- Preserve all formatting, tags, placeholders, and numbers.
- Do not add or remove information.
- If input is from subtitles, keep line breaks and avoid length inflation.
- Style: {style}
"""

def build_user_prompt(source_text: str, target_lang: str, rag_snippets: Optional[List[str]]=None, glossary: Optional[Dict[str, Dict[str,str]]]=None) -> str:
    gloss_text = ""
    if glossary:
        gloss_pairs = []
        for term, row in glossary.items():
            tgt = row.get(target_lang, "")
            if tgt:
                gloss_pairs.append(f"{term} -> {tgt}")
        if gloss_pairs:
            gloss_text = "Glossary mappings (use preferred terms):\n" + "\n".join(gloss_pairs)

    rag_text = ""
    if rag_snippets:
        rag_text = "Domain context (use to resolve terminology):\n" + "\n---\n".join(rag_snippets)

    return f"""
Target language: {target_lang}
Translate the following source text. Use provided glossary and context if present.
Source:
{source_text}

{gloss_text}

{rag_text}
"""

def load_glossary(file) -> Dict[str, Dict[str,str]]:
    # Expect CSV format: term,es,de,ja,fr
    import csv
    glossary = {}
    content = file.getvalue().decode("utf-8", errors="ignore").splitlines()
    reader = csv.DictReader(content)
    for row in reader:
        term = row.get("term") or row.get("Term") or row.get("source") or row.get("Source")
        if not term:
            continue
        glossary[term.strip()] = {
            "es": row.get("es","").strip(),
            "de": row.get("de","").strip(),
            "ja": row.get("ja","").strip(),
            "fr": row.get("fr","").strip(),
            "hi": row.get("hi","").strip(),
        }
    return glossary

# ------------- RAG with FAISS -------------

@st.cache_resource(show_spinner=False)
def build_rag_index_faiss(docs: list[str]):
    # Uses OpenAI embeddings; ensure your OPENAI_API_KEY is set on the server
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    metadatas = [{"id": i} for i in range(len(docs))]
    vs = FAISS.from_texts(docs, embedding=embeddings, metadatas=metadatas)
    return vs

def retrieve_context_faiss(vs, query: str, k: int = 3) -> list[str]:
    if vs is None:
        return []
    res = vs.similarity_search(query, k=k)
    return [r.page_content for r in res]

# ------------- LLM Client -------------

def make_client():
    # Option A (recommended): ensure OPENAI_API_KEY is set in your server environment
    # Option B (not recommended): hardcode your key here
    # os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
    # return OpenAI()
    # Read the API key from environment variable
    api_key = os.getenv("OPENAI_API_KEY")

    # if not api_key:
    #     raise ValueError("OPENAI_API_KEY is not set in environment variables.")

    # # Pass the key explicitly to OpenAI client
    return OpenAI(api_key=api_key)
    
# def translate_chunks(client, chunks: List[str], target_lang_code: str, style: str,
#                      rag_vs=None, glossary=None, model="gpt-4o-mini") -> List[str]:
#     outputs = []
#     system = build_system_prompt(style)
#     for ch in chunks:
#         context = retrieve_context_faiss(rag_vs, ch, k=3) if rag_vs is not None else []
#         user = build_user_prompt(ch, target_lang_code, rag_snippets=context, glossary=glossary)
#         resp = client.chat.completions.create(
#             model=model,
#             temperature=0.2,
#             messages=[
#                 {"role": "system", "content": system},
#                 {"role": "user", "content": user}
#             ]
#         )
#         outputs.append(resp.choices[0].message.content.strip())
#     return outputs
def translate_chunks(client, chunks: List[str], target_lang_code: str, style: str,
                     rag_vs=None, glossary=None, model="gpt-4o-mini") -> List[str]:
    outputs = []
    system = build_system_prompt(style)

    for ch in chunks:
        context = retrieve_context_faiss(rag_vs, ch, k=3) if rag_vs is not None else []
        user = build_user_prompt(ch, target_lang_code, rag_snippets=context, glossary=glossary)

        # Build kwargs dynamically
        kwargs = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ]
        }

        # Only set temperature if not GPT-5 family
        if not model.startswith("gpt-5"):
            kwargs["temperature"] = 0.2

        resp = client.chat.completions.create(**kwargs)
        outputs.append(resp.choices[0].message.content.strip())

    return outputs

# >>> for Q&A: simple QA over plain text
def answer_question_over_text(client, transcript: str, question: str, model: str = "gpt-4o-mini") -> str:
    system = (
        "You are an assistant answering questions strictly based on the provided transcript. "
        "If the answer is not present, say you cannot find it. Do not invent facts."
    )
    user = f"""Transcript:
{transcript}

Question: {question}
Answer in one or two concise sentences, citing exact phrases if helpful."""
    resp = client.chat.completions.create(
        model=model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ]
    )
    return resp.choices[0].message.content.strip()

# >>> for Q&A: build a FAISS index over translated transcript for retrieval-augmented answers
def build_qa_index(text: str):
    chunks = text_to_blocks(text, max_chars=1000)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vs = FAISS.from_texts(chunks, embedding=embeddings)
    return vs

# >>> for Q&A: RAG-based QA using retrieved chunks
def answer_question_rag(client, faiss_vs, question: str, model: str = "gpt-4o-mini") -> str:
    retrieved = faiss_vs.similarity_search(question, k=4)
    contexts = "\n\n---\n\n".join([r.page_content for r in retrieved]) if retrieved else ""
    system = (
        "You are an assistant answering questions strictly based on the retrieved transcript excerpts. "
        "If the answer is not present in the excerpts, say you cannot find it. Do not invent facts."
    )
    user = f"""Excerpts from the translated transcript:
{contexts}

Question: {question}
Answer concisely. If uncertain, say you cannot tell from the excerpts."""
    resp = client.chat.completions.create(
        model=model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ]
    )
    return resp.choices[0].message.content.strip()

# >> Transcript summary and sentiment: extractor function (GLOBAL, based on ORIGINAL transcript)
def extract_global_summary(client, original_text: str, model: str = "gpt-4o-mini") -> dict:
    """
    Extract from the ORIGINAL transcript (not translated):
    - hcp_name
    - rep_name
    - products_discussed
    - hcp_sentiment (sentiment of HCP specifically)
    - summary (3–5 sentences, objective)
    Returns a dict with string fields (empty if not found).
    """
    system = (
        "You are an assistant that strictly extracts factual details and writes a concise, objective summary "
        "from the provided transcript. Do not invent information. If a field is absent, leave it empty."
    )
    user = f"""Transcript:
{original_text}

Tasks:
1) Extract HCP (healthcare professional) name.
2) Extract Rep (representative) name.
3) Extract product(s) discussed (brand/generic if mentioned).
4) Provide a concise 3–5 sentence summary of the discussion.
5) Provide overall sentiment of the HCP (e.g., positive, neutral, cautious, negative) with 1–2 brief reasons.

Output JSON with keys (strings only):
- hcp_name
- rep_name
- products_discussed
- summary
- hcp_sentiment

Only output JSON."""
    resp = client.chat.completions.create(
        model=model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ]
    )
    content = resp.choices[0].message.content.strip()
    import json
    try:
        data = json.loads(content)
        return {
            "hcp_name": data.get("hcp_name", "").strip(),
            "rep_name": data.get("rep_name", "").strip(),
            "products_discussed": data.get("products_discussed", "").strip(),
            "summary": data.get("summary", "").strip(),
            "hcp_sentiment": data.get("hcp_sentiment", "").strip(),
        }
    except Exception:
        return {
            "hcp_name": "",
            "rep_name": "",
            "products_discussed": "",
            "summary": "",
            "hcp_sentiment": "",
        }


# # >>> Summary and Sentiment: extractor function
# def extract_key_details_summary(client, text: str, model: str = "gpt-4o-mini") -> dict:
#     """
#     Extracts: HCP name, Rep name, Product(s) discussed, Summary, Sentiment.
#     Returns a dict with string fields (empty if not found).
#     """
#     system = (
#         "You are an assistant that strictly extracts factual details and writes concise summaries "
#         "from the provided transcript. Do not invent information. "
#         "If a field is not present, leave it empty."
#     )
#     user = f"""Transcript:
# {text}

# Tasks:
# 1) Extract HCP (healthcare professional) name.
# 2) Extract Rep (representative) name.
# 3) Extract product(s) discussed (brand and/or generic if mentioned).
# 4) Provide a concise 3–5 sentence summary of the conversation.
# 5) Provide overall sentiment (e.g., positive, neutral, cautious, negative) and explain briefly.

# Output JSON with keys:
# - hcp_name
# - rep_name
# - products_discussed
# - summary
# - sentiment

# Only output JSON."""
#     resp = client.chat.completions.create(
#         model=model,
#         temperature=0.0,
#         messages=[
#             {"role": "system", "content": system},
#             {"role": "user", "content": user}
#         ]
#     )
#     content = resp.choices[0].message.content.strip()
#     import json
#     try:
#         data = json.loads(content)
#         return {
#             "hcp_name": data.get("hcp_name", "").strip(),
#             "rep_name": data.get("rep_name", "").strip(),
#             "products_discussed": data.get("products_discussed", "").strip(),
#             "summary": data.get("summary", "").strip(),
#             "sentiment": data.get("sentiment", "").strip(),
#         }
#     except Exception:
#         return {
#             "hcp_name": "",
#             "rep_name": "",
#             "products_discussed": "",
#             "summary": "",
#             "sentiment": ""
#         }

# ------------- Streamlit UI -------------

st.set_page_config(page_title="Multilingual Transcript Translator", page_icon="🌐", layout="wide")

st.title("Multilingual Transcript Translator | Summary | Sentiment | Q&A (RAG-powered with FAISS retrieval)")

with st.sidebar:
    st.header("Settings")
    # Removed API key input (uses server-side key)
    model = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini" ,
                                   "gpt-5",
                                    "gpt-5-mini",
                                    "gpt-5-nano",])
    style = st.text_area("Translation style/tone", value=DEFAULT_STYLE)
    rag_enabled = st.checkbox("Enable RAG (domain-aware context)", value=False)
    rag_docs = st.text_area("Domain documents (one block per line)", help="Paste domain-specific notes, terminology, or style guidance.")
    glossary_file = st.file_uploader("Glossary CSV (term,es,de,ja,fr,hi)", type=["csv"])

st.subheader("1) Upload transcript")
uploaded = st.file_uploader("Upload transcript file (.txt or .srt)", type=["txt", "srt"])

st.subheader("2) Choose target languages")
lang_labels = st.multiselect("Languages", list(SUPPORTED_LANGUAGES.keys()), default=["Spanish (es)", "German (de)", "Japanese (ja)", "French (fr)","Hindi (hi)"])

do_translate = st.button("Translate")

# >> Transcript summary and sentiment: Original transcript container
original_plain_text = ""  # will hold full original text independent of translation

if do_translate:
    if not uploaded:
        st.error("Please upload a transcript file.")
        st.stop()

    # Parse file
    filetype = detect_filetype(uploaded.name)
    raw = read_uploaded_file(uploaded)

    srt_mode = (filetype == "srt")
    if srt_mode:
        try:
            subs = parse_srt(raw)
            blocks = srt_to_text_blocks(subs)  # list of (text, meta)
            source_blocks = [b[0] for b in blocks]
            # >> Transcript summary and sentiment: build original_plain_text from original SRT
            original_plain_text = srt_to_plain_text(subs)
        except Exception as e:
            st.error(f"Failed to parse SRT: {e}")
            st.stop()
    else:
        source_blocks = text_to_blocks(raw)
        # >> Transcript summary and sentiment: original text is the uploaded raw text
        original_plain_text = raw

    # Q&A in Global Langauge: cache original transcript and build a global FAISS index for original-language Q&A
    st.session_state["original_transcript_text"] = original_plain_text  # Q&A in Global Langauge
    try:
        st.session_state["global_qa_index"] = build_qa_index(original_plain_text)  # Q&A in Global Langauge
    except Exception as e:
        st.warning(f"Could not build global QA index: {e}")  # Q&A in Global Langauge

    # Build FAISS RAG index if enabled and docs provided
    rag_vs = None
    if rag_enabled:
        docs = [d.strip() for d in rag_docs.splitlines() if d.strip()]
        if docs:
            try:
                rag_vs = build_rag_index_faiss(docs)
            except Exception as e:
                st.warning(f"Could not build RAG index: {e}")

    # Load glossary
    glossary = None
    if glossary_file:
        try:
            glossary = load_glossary(glossary_file)
        except Exception as e:
            st.warning(f"Could not parse glossary: {e}")

    client = make_client()

    # >> Transcript summary and sentiment: Generate and display GLOBAL summary/sentiment BEFORE any translation
    with st.expander(">> Transcript summary and sentiment", expanded=True):
        try:
            global_details = extract_global_summary(client, original_plain_text, model=model)
            st.session_state["global_summary"] = global_details  # cache
            st.markdown(f"- HCP name: {global_details['hcp_name'] or 'Not found'}")
            st.markdown(f"- Rep name: {global_details['rep_name'] or 'Not found'}")
            st.markdown(f"- Product(s) discussed: {global_details['products_discussed'] or 'Not found'}")
            st.markdown("- Summary:")
            st.write(global_details["summary"] or "Not available")
            st.markdown(f"- HCP Sentiment: {global_details['hcp_sentiment'] or 'Not available'}")
        except Exception as e:
            st.warning(f"Could not generate transcript summary and sentiment: {e}")

    # Translate per language
    for label in lang_labels:
        lang_code = SUPPORTED_LANGUAGES[label]
        st.write(f"Translating to {label}...")
        out_blocks = translate_chunks(client, source_blocks, lang_code, style, rag_vs, glossary, model=model)

        if srt_mode:
            # Reconstruct SRT with original timings
            new_subs = []
            for (content, (idx, start_ms, end_ms)), translated in zip(blocks, out_blocks):
                sub = srt.Subtitle(
                    index=idx,
                    start=ms_to_srt_time(start_ms),
                    end=ms_to_srt_time(end_ms),
                    content=translated
                )
                new_subs.append(sub)
            srt_output = srt.compose(new_subs)
            st.download_button(
                label=f"Download {label} SRT",
                data=srt_output.encode("utf-8"),
                file_name=f"translation_{SUPPORTED_LANGUAGES[label]}.srt",
                mime="application/x-subrip"
            )
            # >>> for Q&A: also store a plain-text version for Q&A, plus the SRT
            # We can join the translated blocks to form the plain text for QA
            plain_text = "\n".join(out_blocks)
            st.session_state["translations"][lang_code] = {"text": plain_text, "srt": srt_output}

            # >>> for Q&A: optionally build a FAISS index over the plain text to support RAG Q&A
            try:
                st.session_state["qa_indexes"][lang_code] = build_qa_index(plain_text)
            except Exception as e:
                st.warning(f"Could not build QA index for {label}: {e}")

            # # >>> Summary and Sentiment: generate and display details for this language
            # with st.expander(f"Summary and Sentiment ({label})", expanded=True):
            #     try:
            #         details = extract_key_details_summary(client, plain_text, model=model)
            #         st.markdown(f"- HCP name: {details['hcp_name'] or 'Not found'}")
            #         st.markdown(f"- Rep name: {details['rep_name'] or 'Not found'}")
            #         st.markdown(f"- Product(s) discussed: {details['products_discussed'] or 'Not found'}")
            #         st.markdown("- Summary:")
            #         st.write(details["summary"] or "Not available")
            #         st.markdown(f"- Sentiment: {details['sentiment'] or 'Not available'}")
            #         st.session_state["extracted_details"][lang_code] = details
            #     except Exception as e:
            #         st.warning(f"Could not generate summary and sentiment for {label}: {e}")

        else:
            full_text = "\n\n".join(out_blocks)
            st.text_area(f"Preview ({label})", value=full_text, height=300)
            st.download_button(
                label=f"Download {label} text",
                data=full_text.encode("utf-8"),
                file_name=f"translation_{SUPPORTED_LANGUAGES[label]}.txt",
                mime="text/plain"
            )

            # >>> for Q&A: store translated text for QA (no SRT)
            st.session_state["translations"][lang_code] = {"text": full_text, "srt": None}

            # >>> for Q&A: build FAISS index for QA
            try:
                st.session_state["qa_indexes"][lang_code] = build_qa_index(full_text)
            except Exception as e:
                st.warning(f"Could not build QA index for {label}: {e}")

            # # >>> Summary and Sentiment: generate and display details for this language
            # with st.expander(f"Summary and Sentiment ({label})", expanded=True):
            #     try:
            #         details = extract_key_details_summary(client, full_text, model=model)
            #         st.markdown(f"- HCP name: {details['hcp_name'] or 'Not found'}")
            #         st.markdown(f"- Rep name: {details['rep_name'] or 'Not found'}")
            #         st.markdown(f"- Product(s) discussed: {details['products_discussed'] or 'Not found'}")
            #         st.markdown("- Summary:")
            #         st.write(details["summary"] or "Not available")
            #         st.markdown(f"- Sentiment: {details['sentiment'] or 'Not available'}")
            #         st.session_state["extracted_details"][lang_code] = details
            #     except Exception as e:
            #         st.warning(f"Could not generate summary and sentiment for {label}: {e}")

# ============ Q&A Section ============

# Q&A in Global Langauge: Tabs for Original vs Translated Q&A
st.subheader("3) Q&A")  # Q&A in Global Langauge
tab1, tab2 = st.tabs(["Original transcript (global language)", "Translated transcript(s)"])  # Q&A in Global Langauge

with tab1:  # Q&A in Global Langauge
    st.markdown("Ask questions based on the ORIGINAL transcript (e.g., English).")
    # Show the global summary (optional quick reference)
    gs = st.session_state.get("global_summary", {})
    if gs and (gs.get("summary") or gs.get("hcp_name") or gs.get("rep_name") or gs.get("products_discussed")):
        with st.expander(">> Transcript summary and sentiment (original transcript)", expanded=False):
            st.markdown(f"- HCP name: {gs.get('hcp_name') or 'Not found'}")
            st.markdown(f"- Rep name: {gs.get('rep_name') or 'Not found'}")
            st.markdown(f"- Product(s) discussed: {gs.get('products_discussed') or 'Not found'}")
            st.markdown("- Summary:")
            st.write(gs.get("summary") or "Not available")
            st.markdown(f"- HCP Sentiment: {gs.get('hcp_sentiment') or 'Not available'}")

    # original_question = st.text_input("Your question about the original transcript")  # Q&A in Global Langauge
    original_question = st.text_input("Your question (e.g., 'What is the name of the HCP?' or 'Which product is discussed?')")
    ask_original_btn = st.button("Ask (original)")  # Q&A in Global Langauge

    if ask_original_btn and original_question.strip():  # Q&A in Global Langauge
        if not st.session_state["original_transcript_text"]:
            st.warning("Please upload and process a transcript first.")
        else:
            client = make_client()
            # Choose RAG over original transcript if global index exists; otherwise simple QA
            try:
                if st.session_state["global_qa_index"] is not None:
                    answer = answer_question_rag(client, st.session_state["global_qa_index"], original_question, model=model)
                else:
                    answer = answer_question_over_text(client, st.session_state["original_transcript_text"], original_question, model=model)
                st.write("Answer:")
                st.write(answer)
            except Exception as e:
                st.error(f"Q&A on original transcript failed: {e}")

with tab2:  # Existing translated Q&A
    st.markdown("Ask questions based on any translated transcript.")
    available_langs = list(st.session_state.get("translations", {}).keys())
    if not available_langs:
        st.info("Translate first to enable Q&A over translated transcripts.")
    else:
        lang_for_qa = st.selectbox("Select translation to query", available_langs)
        use_rag_for_qa = st.checkbox("Use retrieval (FAISS) for Q&A", value=True)
        question = st.text_input("Your question about the selected translation")
        ask_btn = st.button("Ask (translation)")
        if ask_btn and question.strip():
            client = make_client()
            try:
                if use_rag_for_qa and lang_for_qa in st.session_state["qa_indexes"]:
                    answer = answer_question_rag(client, st.session_state["qa_indexes"][lang_for_qa], question, model=model)
                else:
                    answer = answer_question_over_text(client, st.session_state["translations"][lang_for_qa]["text"], question, model=model)
                st.write("Answer:")
                st.write(answer)
            except Exception as e:
                st.error(f"Q&A on translated transcript failed: {e}")

# Notes:
# - We kept your existing translated Q&A intact but moved it into the second tab.
# - We added a new first tab that queries the ORIGINAL transcript. It uses a separate
#   FAISS index (st.session_state['global_qa_index']) built from the original text.
# - If you prefer to simplify, you can remove the checkbox “Use retrieval (FAISS) for Q&A)”
#   from the translated tab and always use RAG; just delete the checkbox and branch.
# - No removal is strictly required, but if you had an older single Q&A section,
#   you can delete it to avoid duplication, since the two-tab layout supersedes it.




# Old One Before Global
# >>> for Q&A: Q&A section after translation
# st.subheader("3) Ask questions about the translated transcript")  # >>> for Q&A

# # >> Transcript summary and sentiment: show the global block outside of translation button too (if already computed)
# if st.session_state["global_summary"]["summary"] or st.session_state["global_summary"]["hcp_name"] \
#    or st.session_state["global_summary"]["rep_name"] or st.session_state["global_summary"]["products_discussed"]:
#     with st.expander(">> Transcript summary and sentiment (from original transcript)", expanded=False):
#         gs = st.session_state["global_summary"]
#         st.markdown(f"- HCP name: {gs['hcp_name'] or 'Not found'}")
#         st.markdown(f"- Rep name: {gs['rep_name'] or 'Not found'}")
#         st.markdown(f"- Product(s) discussed: {gs['products_discussed'] or 'Not found'}")
#         st.markdown("- Summary:")
#         st.write(gs["summary"] or "Not available")
#         st.markdown(f"- HCP Sentiment: {gs['hcp_sentiment'] or 'Not available'}")

# available_langs = list(st.session_state.get("translations", {}).keys())  # >>> for Q&A
# if not available_langs:  # >>> for Q&A
#     st.info("Translate first to enable Q&A.")  # >>> for Q&A
# else:  # >>> for Q&A
#     # Choose which language's translation to query  # >>> for Q&A
#     lang_for_qa = st.selectbox("Select translation to query", available_langs)  # >>> for Q&A
#     # Option to use retrieval for Q&A  # >>> for Q&A
#     use_rag_for_qa = st.checkbox("Use retrieval (FAISS) for Q&A", value=True)  # >>> for Q&A
#     # Question input  # >>> for Q&A
#     question = st.text_input("Your question (e.g., 'What is the name of the HCP?' or 'Which product is discussed?')")  # >>> for Q&A
#     ask_btn = st.button("Ask")  # >>> for Q&A

#     if ask_btn and question.strip():  # >>> for Q&A
#         client = make_client()  # reuse the same client  # >>> for Q&A
#         model_choice = "gpt-4o-mini"  # default; or reuse `model` from sidebar  # >>> for Q&A
#         try:
#             if use_rag_for_qa and lang_for_qa in st.session_state["qa_indexes"]:
#                 answer = answer_question_rag(client, st.session_state["qa_indexes"][lang_for_qa], question, model=model)  # >>> for Q&A
#             else:
#                 answer = answer_question_over_text(client, st.session_state["translations"][lang_for_qa]["text"], question, model=model)  # >>> for Q&A
#             st.write("Answer:")  # >>> for Q&A
#             st.write(answer)    # >>> for Q&A
#         except Exception as e:
#             st.error(f"Q&A failed: {e}")  # >>> for Q&A


#         #     st.text_area(f"Preview ({label})", value=srt_output, height=300)
#         # else:
#         #     full_text = "\n\n".join(out_blocks)
#         #     st.download_button(
#         #         label=f"Download {label} text",
#         #         data=full_text.encode("utf-8"),
#         #         file_name=f"translation_{SUPPORTED_LANGUAGES[label]}.txt",
#         #         mime="text/plain"
#         #     )
#         #     st.text_area(f"Preview ({label})", value=full_text, height=300)