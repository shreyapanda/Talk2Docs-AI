import streamlit as st
from groq import Groq
import os
import json
import re
import requests
from dotenv import load_dotenv

# Document Parsing
import PyPDF2
import docx

# Keyword Extraction & Visualization
import yake
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

# RAG (Retrieval-Augmented Generation)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Talk2Docs AI",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed",
)

load_dotenv()

# ─── CSS Styling ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Google Fonts ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Poppins:wght@700;800&display=swap');

    /* ── Global font ── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Hero header ── */
    .t2d-hero {
        background: linear-gradient(135deg, #0d1b3e 0%, #0a3572 50%, #1565c0 100%);
        border-radius: 16px;
        padding: 38px 44px 32px;
        margin-bottom: 28px;
        box-shadow: 0 8px 32px rgba(13,27,62,0.35);
    }
    .t2d-hero h1 {
        font-family: 'Poppins', sans-serif;
        font-size: 2.6rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0 0 6px;
        letter-spacing: -0.5px;
    }
    .t2d-hero p {
        font-size: 1rem;
        color: #90caf9;
        margin: 0;
        font-weight: 500;
    }
    .t2d-hero .accent { color: #42a5f5; }

    /* ── Tab bar ── */
    .stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 2px solid #1565c0; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 9px 20px;
        font-weight: 600;
        font-size: 0.88rem;
        color: #1565c0;
        background: transparent;
        transition: background 0.2s;
    }
    .stTabs [aria-selected="true"] {
        background: #1565c0 !important;
        color: #ffffff !important;
    }

    /* ── Primary buttons ── */
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0d47a1 0%, #1976d2 100%);
        color: #fff;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        letter-spacing: 0.3px;
        transition: opacity 0.2s, transform 0.1s;
    }
    .stButton > button[kind="primary"]:hover {
        opacity: 0.9;
        transform: translateY(-1px);
    }
    .stButton > button:not([kind="primary"]) {
        border: 1.5px solid #1565c0;
        color: #1565c0;
        border-radius: 8px;
        font-weight: 600;
        background: transparent;
        transition: background 0.2s, color 0.2s;
    }
    .stButton > button:not([kind="primary"]):hover {
        background: #e3f2fd;
    }

    /* ── Settings expander ── */
    .settings-box {
        background: #f0f7ff;
        border: 1.5px solid #90caf9;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 16px;
    }

    /* ── Section subheaders ── */
    h2, h3 {
        color: #0d47a1;
        font-family: 'Poppins', sans-serif;
        font-weight: 700;
    }

    /* ── Dictionary card ── */
    .dict-card {
        background: linear-gradient(135deg, #0d1b3e 0%, #0a3572 100%);
        border-radius: 14px;
        padding: 22px 26px;
        margin: 12px 0;
        border-left: 5px solid #42a5f5;
        color: white;
    }
    .dict-word { font-size: 2rem; font-weight: 800; color: #64b5f6; font-family: 'Poppins', sans-serif; }
    .dict-phonetic { font-size: 0.95rem; color: #90caf9; margin-bottom: 10px; }
    .pos-badge {
        display: inline-block;
        background: #1565c0;
        color: white;
        padding: 3px 12px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        margin: 6px 0;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }
    .def-item { margin: 6px 0 6px 14px; color: #e3f2fd; line-height: 1.6; }
    .example-text { color: #90caf9; font-style: italic; }
    .syn-tag {
        display: inline-block;
        background: #0d47a1;
        color: #90caf9;
        padding: 2px 10px;
        border-radius: 6px;
        font-size: 0.78rem;
        margin: 2px;
    }

    /* ── Info/success/warning boxes ── */
    .stAlert {
        border-radius: 10px;
        font-weight: 500;
    }

    /* ── Two-column dashboard panels ── */
    .left-panel {
        background: #f0f7ff;
        border: 1.5px solid #90caf9;
        border-radius: 14px;
        padding: 24px 20px;
        height: 100%;
        min-height: 520px;
    }
    .right-panel {
        background: #ffffff;
        border: 1.5px solid #e3f2fd;
        border-radius: 14px;
        padding: 24px 22px;
        min-height: 520px;
    }
    .panel-label {
        font-family: 'Poppins', sans-serif;
        font-size: 0.78rem;
        font-weight: 700;
        color: #1565c0;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 12px;
    }

    /* ── Hide default Streamlit header/footer/sidebar toggle/deploy ── */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    [data-testid="collapsedControl"] { display: none; }
    [data-testid="stDeployButton"] { display: none !important; }
    .stDeployButton { display: none !important; }
    button[data-testid="stDeployButton"] { display: none !important; }
    [title="Deploy this app"] { display: none !important; }
    header [data-testid="stToolbar"] { display: none !important; }
    header { visibility: hidden !important; }
</style>
""", unsafe_allow_html=True)

# ─── Common word list (to detect "difficult" words) ─────────────────────────────
COMMON_WORDS = set("""
the be to of and a in that have it for on with he as you do at
this but his by from they we say her she or an will my one all
would there their what so up out if about who get which go me
when make can like time no just him know take people into year
your good some could them see other than then now look only come
its over think also back after use two how our work first well
way even new want because any these give day most us
""".split())

# ─── Helpers ─────────────────────────────────────────────────────────────────────

def get_groq_client(api_key: str):
    try:
        return Groq(api_key=api_key)
    except Exception as e:
        st.error(f"Failed to initialise Groq client: {e}")
        return None


def extract_text(file, extension: str) -> str:
    """Return plain text from txt / pdf / docx uploads."""
    text = ""
    try:
        if extension == "txt":
            text = file.read().decode("utf-8", errors="replace")
        elif extension == "pdf":
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                text += (page.extract_text() or "") + "\n"
        elif extension == "docx":
            doc = docx.Document(file)
            text = "\n".join(p.text for p in doc.paragraphs)
    except Exception as e:
        st.error(f"Error reading file: {e}")
    return text


def build_wordcloud(text: str):
    """Extract keywords with YAKE and generate a WordCloud figure."""
    if not text.strip():
        return None, []
    kw_extractor = yake.KeywordExtractor(lan="en", n=2, dedupLim=0.9, top=20)
    keywords = kw_extractor.extract_keywords(text)
    wc = WordCloud(width=800, height=400, background_color="white", colormap="viridis").generate(text)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    return fig, keywords


@st.cache_resource(show_spinner="Loading embedding model…")
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def build_rag_chain(text: str, api_key: str, model: str):
    """Chunk text → embed → FAISS → LangChain RetrievalQA."""
    try:
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_text(text)
        if not chunks:
            st.warning("Document is empty – cannot build QA index.")
            return None
        embeddings = load_embeddings()
        vectorstore = FAISS.from_texts(chunks, embeddings)
        llm = ChatGroq(groq_api_key=api_key, model_name=model, temperature=0.1)
        return RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        )
    except Exception as e:
        st.error(f"Error building Document QA index: {e}")
        return None


# ─── Visual Summary Helpers ───────────────────────────────────────────────────────

def generate_mermaid_flowchart(text: str, api_key: str, model: str) -> str:
    """Ask LLM to produce a Mermaid flowchart from the document."""
    client = get_groq_client(api_key)
    if not client:
        return ""
    prompt = (
        "You are a diagram expert. Read the following text and produce a Mermaid.js FLOWCHART (TD direction) "
        "that captures the main process, steps, or logic described. "
        "Output ONLY valid Mermaid code starting with 'flowchart TD'. "
        "Use simple alphanumeric node IDs. No markdown fences. Max 15 nodes.\n\n"
        f"TEXT:\n{text[:3000]}"
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a Mermaid.js diagram generator."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=1024,
        )
        raw = resp.choices[0].message.content.strip()
        # Strip markdown fences if LLM wraps it
        raw = re.sub(r"```(?:mermaid)?", "", raw).strip().strip("`").strip()
        return raw
    except Exception as e:
        st.error(f"Flowchart generation failed: {e}")
        return ""


def render_mermaid(mermaid_code: str):
    """Render Mermaid diagram using CDN inside an HTML component."""
    html = f"""
    <div style="background:#0f172a; border-radius:12px; padding:20px;">
      <pre class="mermaid" style="background:#0f172a; color:#e2e8f0;">
{mermaid_code}
      </pre>
    </div>
    <script type="module">
      import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
      mermaid.initialize({{ startOnLoad: true, theme: 'dark' }});
    </script>
    """
    st.components.v1.html(html, height=520, scrolling=True)


def generate_mindmap_data(text: str, api_key: str, model: str) -> dict:
    """Ask LLM to extract mind map topics as JSON."""
    client = get_groq_client(api_key)
    if not client:
        return {}
    prompt = (
        "Analyse the following text and extract a mind map structure. "
        "Return ONLY a valid JSON object in this exact format:\n"
        '{"center": "Main Topic", "branches": [{"topic": "Branch 1", "subtopics": ["sub1","sub2"]}, ...]}\n'
        "Limit to 5 branches, each with max 3 subtopics. No extra text.\n\n"
        f"TEXT:\n{text[:3000]}"
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a mind-map JSON generator."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=800,
        )
        raw = resp.choices[0].message.content.strip()
        raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
        return json.loads(raw)
    except Exception as e:
        st.error(f"Mind map generation failed: {e}")
        return {}


def render_mindmap_pyvis(data: dict):
    """Build an interactive pyvis mind map and render inside Streamlit."""
    try:
        from pyvis.network import Network
        net = Network(height="500px", width="100%", bgcolor="#0f172a", font_color="#e2e8f0", directed=False)
        net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=150)

        center = data.get("center", "Main Topic")
        net.add_node(center, label=center, color="#7c3aed", size=35, font={"size": 18, "color": "#ffffff"})

        colors = ["#0ea5e9", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6"]
        for i, branch in enumerate(data.get("branches", [])):
            b_label = branch.get("topic", f"Branch {i+1}")
            b_color = colors[i % len(colors)]
            net.add_node(b_label, label=b_label, color=b_color, size=25, font={"size": 14, "color": "#ffffff"})
            net.add_edge(center, b_label, color="#475569", width=2)
            for sub in branch.get("subtopics", []):
                net.add_node(sub, label=sub, color="#1e293b", size=15,
                             border_width=2, border_color=b_color,
                             font={"size": 11, "color": "#cbd5e1"})
                net.add_edge(b_label, sub, color="#334155", width=1)

        html_str = net.generate_html()
        st.components.v1.html(html_str, height=540, scrolling=False)
    except Exception as e:
        st.error(f"Mind map rendering failed: {e}")


def build_concept_graph(text: str):
    """Build and display a keyword co-occurrence concept graph using networkx + matplotlib."""
    kw_extractor = yake.KeywordExtractor(lan="en", n=1, dedupLim=0.9, top=18)
    keywords = [kw for kw, _ in kw_extractor.extract_keywords(text)]
    if len(keywords) < 4:
        st.warning("Not enough keywords found. Try with a longer document.")
        return

    # Build co-occurrence: keywords near each other in text = connected
    G = nx.Graph()
    for kw in keywords:
        G.add_node(kw)

    words_lower = text.lower().split()
    for i, word in enumerate(words_lower):
        window = words_lower[i: i + 12]
        matching = [kw for kw in keywords if kw.lower() in window]
        for a in range(len(matching)):
            for b in range(a + 1, len(matching)):
                if G.has_edge(matching[a], matching[b]):
                    G[matching[a]][matching[b]]["weight"] += 1
                else:
                    G.add_edge(matching[a], matching[b], weight=1)

    # Remove isolated nodes
    G.remove_nodes_from(list(nx.isolates(G)))
    if G.number_of_nodes() == 0:
        st.warning("Could not find connections between concepts.")
        return

    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    pos = nx.spring_layout(G, seed=42, k=2.5)
    degrees = dict(G.degree())
    node_sizes = [300 + degrees[n] * 200 for n in G.nodes()]
    edge_weights = [G[u][v]["weight"] for u, v in G.edges()]
    max_w = max(edge_weights) if edge_weights else 1

    nx.draw_networkx_edges(G, pos, ax=ax, width=[1 + 3 * w / max_w for w in edge_weights],
                           edge_color="#475569", alpha=0.7)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_sizes,
                           node_color=list(range(len(G.nodes()))),
                           cmap=plt.cm.plasma, alpha=0.9)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=9, font_color="#e2e8f0", font_weight="bold")

    ax.set_title("Key Concept Relationship Graph", color="#e2e8f0", fontsize=14, fontweight="bold", pad=15)
    ax.axis("off")
    plt.tight_layout()
    st.pyplot(fig)
    st.caption("Node size = how connected a concept is. Edge thickness = how often concepts appear together.")


# ─── Dictionary Helpers ───────────────────────────────────────────────────────────

def lookup_word(word: str) -> dict | None:
    """Call Free Dictionary API. Returns parsed data or None."""
    word = word.strip().lower()
    if not word:
        return None
    try:
        r = requests.get(f"https://api.dictionaryapi.dev/api/v2/entries/en/{word}", timeout=8)
        if r.status_code == 200:
            return r.json()[0]
        return None
    except Exception:
        return None


def render_dict_entry(entry: dict):
    """Render a dictionary entry as a styled card."""
    word = entry.get("word", "")
    phonetics = entry.get("phonetics", [])
    phonetic_text = next((p.get("text", "") for p in phonetics if p.get("text")), "")

    html = f"""
    <div class="dict-card">
      <div class="dict-word">{word}</div>
      <div class="dict-phonetic">{phonetic_text}</div>
    """
    for meaning in entry.get("meanings", []):
        pos = meaning.get("partOfSpeech", "")
        html += f'<span class="pos-badge">{pos}</span><br/>'
        for i, defn in enumerate(meaning.get("definitions", [])[:3], 1):
            d = defn.get("definition", "")
            ex = defn.get("example", "")
            html += f'<div class="def-item"><b>{i}.</b> {d}'
            if ex:
                html += f'<br/><span class="example-text">"{ex}"</span>'
            html += "</div>"
        syns = meaning.get("synonyms", [])[:6]
        if syns:
            html += "<div style='margin-top:6px;'><b style='color:#94a3b8;font-size:0.8rem;'>Synonyms:</b> "
            html += " ".join(f'<span class="syn-tag">{s}</span>' for s in syns)
            html += "</div>"
        ants = meaning.get("antonyms", [])[:4]
        if ants:
            html += "<div style='margin-top:4px;'><b style='color:#94a3b8;font-size:0.8rem;'>Antonyms:</b> "
            html += " ".join(f'<span class="syn-tag" style="background:#4c0519; color:#fda4af;">{a}</span>' for a in ants)
            html += "</div>"
        html += "<hr style='border-color:#334155; margin: 10px 0;'/>"
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def find_difficult_words(text: str, top_n: int = 20) -> list[str]:
    """Return uncommon words (len > 7) not in the common-word list."""
    words = re.findall(r"\b[a-zA-Z]{8,}\b", text)
    seen = set()
    result = []
    for w in words:
        wl = w.lower()
        if wl not in COMMON_WORDS and wl not in seen:
            seen.add(wl)
            result.append(wl)
        if len(result) >= top_n:
            break
    return result


# ─── API Key & Settings (no sidebar) ────────────────────────────────────────────

api_key = os.getenv("GROQ_API_KEY", "")


# ─── Main ────────────────────────────────────────────────────────────────────────

# Full-width hero
st.markdown("""
<div class="t2d-hero">
    <h1>Talk2Docs AI</h1>
    <p>Summarize &nbsp;·&nbsp; Visualize &nbsp;·&nbsp; Chat &nbsp;·&nbsp; Dictionary &nbsp;—&nbsp; <span class="accent">TXT, PDF &amp; DOCX</span></p>
</div>
""", unsafe_allow_html=True)

input_mode = st.radio("Input method:", ["File Upload", "Paste Text"], horizontal=True)
text_content, doc_label = "", "Pasted Text"

if input_mode == "Paste Text":
    text_content = st.text_area("Paste your text here:", height=250)
else:
    uploaded = st.file_uploader("Upload a document", type=["txt", "pdf", "docx"])
    if uploaded:
        doc_label = uploaded.name
        ext = uploaded.name.rsplit(".", 1)[-1].lower()
        with st.spinner(f"Reading {ext.upper()} file…"):
            text_content = extract_text(uploaded, ext)
        if text_content.strip():
            st.success(f"Loaded **{uploaded.name}**")
            with st.expander("Document preview"):
                st.write(text_content[:1500] + ("…" if len(text_content) > 1500 else ""))
        else:
            st.warning("Could not extract any text from this file.")

# ─── Settings expander ────────────────────────────────────────────────────────
with st.expander("Settings", expanded=False):
    s_col1, s_col2, s_col3 = st.columns(3)
    with s_col1:
        if not api_key:
            api_key = st.text_input("Groq API Key", type="password",
                                    help="Get your free key at groq.com")
    with s_col2:
        selected_model = st.selectbox(
            "Model",
            ["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "gemma2-9b-it"],
            index=0,
        )
        summary_format = st.selectbox(
            "Summary Format",
            ["Bullet Points", "Short Paragraph", "Detailed Analysis", "Key Takeaways"],
        )
    with s_col3:
        temperature = st.slider("Creativity (Temperature)", 0.0, 1.0, 0.5, 0.1)

if not api_key:
    api_key = os.getenv("GROQ_API_KEY", "")

# ─── Feature Tabs ─────────────────────────────────────────────────────────────

if text_content.strip() and api_key:
    st.divider()
    tab_sum, tab_ideas, tab_kw, tab_visual, tab_dict, tab_chat = st.tabs([
        "Summary",
        "Content Ideas",
        "Keywords & Word Cloud",
        "Smart Visual Summary",
        "Dictionary",
        "Chat with Doc (RAG)",
    ])

    # ── Tab 1: Summary ────────────────────────────────────────────────────────
    with tab_sum:
        st.subheader("Generate a Summary")
        if st.button("Summarise", type="primary"):
            client = get_groq_client(api_key)
            if client:
                prompt = (
                    f"Summarise the following text using the format: {summary_format}.\n\n"
                    f"Text:\n{text_content}"
                )
                with st.spinner("Generating summary…"):
                    try:
                        resp = client.chat.completions.create(
                            model=selected_model,
                            messages=[
                                {"role": "system", "content": "You are an expert summariser."},
                                {"role": "user", "content": prompt},
                            ],
                            temperature=temperature,
                            max_tokens=2048,
                        )
                        st.markdown("### Summary")
                        st.info(resp.choices[0].message.content)
                    except Exception as e:
                        st.error(f"Summary failed: {e}")

    # ── Tab 2: Content Ideas ──────────────────────────────────────────────────
    with tab_ideas:
        st.subheader("Brainstorm Content Ideas")
        if st.button("Generate Ideas"):
            client = get_groq_client(api_key)
            if client:
                prompt = (
                    "Based on this text, generate 5 engaging content ideas "
                    "(blog posts, tweets, newsletters, etc.).\n\nText:\n" + text_content
                )
                with st.spinner("Brainstorming…"):
                    try:
                        resp = client.chat.completions.create(
                            model=selected_model,
                            messages=[
                                {"role": "system", "content": "You are a creative content strategist."},
                                {"role": "user", "content": prompt},
                            ],
                            temperature=min(temperature + 0.2, 1.0),
                            max_tokens=2048,
                        )
                        st.markdown("### Content Ideas")
                        st.success(resp.choices[0].message.content)
                    except Exception as e:
                        st.error(f"Idea generation failed: {e}")

    # ── Tab 3: Keywords & WordCloud ───────────────────────────────────────────
    with tab_kw:
        st.subheader("Keywords & Word Cloud")
        if st.button("Extract Keywords"):
            with st.spinner("Analysing keywords…"):
                fig, keywords = build_wordcloud(text_content)
            if fig:
                col1, col2 = st.columns([2, 1])
                with col1:
                    st.markdown("**Word Cloud**")
                    st.pyplot(fig)
                with col2:
                    st.markdown("**Top Keywords (YAKE)**")
                    for kw, score in keywords:
                        st.caption(f"{kw}  —  score: {score:.4f}")

    # ── Tab 4: Smart Visual Summary ───────────────────────────────────────────
    with tab_visual:
        st.subheader("Smart Visual Summary")
        st.markdown("Transform your document into visual representations powered by AI.")

        viz_col1, viz_col2, viz_col3 = st.columns(3)
        with viz_col1:
            gen_flow = st.button("Generate Flowchart", use_container_width=True, type="primary")
        with viz_col2:
            gen_mind = st.button("Generate Mind Map", use_container_width=True, type="primary")
        with viz_col3:
            gen_concept = st.button("Build Concept Graph", use_container_width=True, type="primary")

        st.divider()

        if gen_flow:
            with st.spinner("Generating flowchart…"):
                mermaid_code = generate_mermaid_flowchart(text_content, api_key, selected_model)
            if mermaid_code:
                st.markdown("#### Flowchart")
                st.caption("Interactive Mermaid.js diagram — zoom and pan in the box below.")
                render_mermaid(mermaid_code)
                with st.expander("View Mermaid source code"):
                    st.code(mermaid_code, language="text")

        if gen_mind:
            with st.spinner("Extracting topics for mind map…"):
                mindmap_data = generate_mindmap_data(text_content, api_key, selected_model)
            if mindmap_data:
                st.markdown("#### Interactive Mind Map")
                st.caption("Drag nodes to rearrange. Scroll to zoom.")
                render_mindmap_pyvis(mindmap_data)
                with st.expander("View raw mind map data"):
                    st.json(mindmap_data)

        if gen_concept:
            with st.spinner("Building concept relationship graph…"):
                st.markdown("#### Key Concept Relationship Graph")
                build_concept_graph(text_content)

    # ── Tab 5: Dictionary ─────────────────────────────────────────────────────
    with tab_dict:
        st.subheader("Dictionary Lookup")

        d_col1, d_col2 = st.columns([3, 1])
        with d_col1:
            search_word = st.text_input("Enter a word to look up:", placeholder="e.g. algorithm, synthesis…")
        with d_col2:
            st.markdown("<br/>", unsafe_allow_html=True)
            look_up = st.button("Look Up", type="primary", use_container_width=True)

        if look_up and search_word.strip():
            with st.spinner(f'Looking up "{search_word}"…'):
                entry = lookup_word(search_word)
            if entry:
                render_dict_entry(entry)
            else:
                st.error(f'The word **"{search_word}"** was not found. Check the spelling and try again.')

        st.divider()
        st.markdown("#### Difficult Words in Your Document")
        st.caption("Uncommon or longer words found in your document. Click any to look it up instantly.")

        difficult = find_difficult_words(text_content)
        if difficult:
            cols_per_row = 5
            for row_start in range(0, len(difficult), cols_per_row):
                row_words = difficult[row_start: row_start + cols_per_row]
                btn_cols = st.columns(len(row_words))
                for col, w in zip(btn_cols, row_words):
                    if col.button(w, key=f"dw_{w}"):
                        with st.spinner(f'Looking up "{w}"…'):
                            entry = lookup_word(w)
                        if entry:
                            render_dict_entry(entry)
                        else:
                            st.warning(f'No definition found for "{w}".')
        else:
            st.info("No difficult words detected in the current document.")

    # ── Tab 6: Chat with Doc (RAG) ────────────────────────────────────────────
    with tab_chat:
        st.subheader(f"Chat with Document: {doc_label}")
        st.info(
            "RAG grounds answers strictly in your document — "
            "the AI won't hallucinate facts outside the text."
        )

        text_hash = len(text_content)
        if "qa_chain" not in st.session_state or st.session_state.get("qa_text_hash") != text_hash:
            with st.spinner("Building document index… (first time may take ~30 s)"):
                chain = build_rag_chain(text_content, api_key, selected_model)
                if chain:
                    st.session_state.qa_chain = chain
                    st.session_state.qa_text_hash = text_hash
                    st.success("Index ready. Ask a question below.")

        if st.session_state.get("qa_chain"):
            question = st.text_input("Your question:")
            if question:
                with st.spinner("Searching document…"):
                    try:
                        result = st.session_state.qa_chain.invoke(question)
                        st.markdown("**Answer:**")
                        st.write(result.get("result", result))
                    except Exception as e:
                        st.error(f"QA failed: {e}")

elif text_content.strip() and not api_key:
    st.warning("Please enter your Groq API key in the Settings section above to continue.")

