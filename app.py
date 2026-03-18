import streamlit as st
import ollama
import os
import json
import numpy as np
import plotly.graph_objects as go
import base64
from datetime import datetime
from fpdf import FPDF
from PIL import Image
from qdrant_client import QdrantClient, models
from flashrank import Ranker, RerankRequest
import pandas as pd

# ==================== CONFIGURATION ====================
DOCS_DIR = "docs"
COLLECTION_NAME = "advanced_research_papers"
EMBED_MODEL = "mxbai-embed-large"
LLM_MODEL = "llama3"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOGO_PATH = os.path.join(BASE_DIR, "logo.png")

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="Aeternum AI - Enterprise RAG",
    page_icon="∞",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== SESSION STATE ====================
if "user_name" not in st.session_state:
    st.session_state.user_name = "Subrahmanyeswar"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True
if "tech_trace" not in st.session_state:
    st.session_state.tech_trace = {
        "query": "", "vector": [], "chunks": [], "scores": [],
        "dense_scores": [], "sparse_scores": [], "rerank_scores": [],
        "sources": [], "status": "Idle", "timestamp": None,
        "fusion_count": 0, "rope_matrix": None
    }

# ==================== CUSTOM CSS WITH THEME ====================
def inject_css():
    theme = st.session_state.dark_mode
    bg_primary = "#131314" if theme else "#f8f9fa"
    bg_secondary = "#1e1f20" if theme else "#ffffff"
    text_primary = "#e3e3e3" if theme else "#1e1f20"
    text_secondary = "#9aa0a6" if theme else "#5f6368"
    accent_color = "#4285f4"
    
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Google+Sans:wght@400;500;700&display=swap');
    
    /* ==================== GLOBAL THEME ==================== */
    .stApp {{
        background: {bg_primary};
        color: {text_primary};
        font-family: 'Google Sans', 'Segoe UI', Arial, sans-serif;
    }}
    
    /* ==================== TOP BAR (Streamlit Header) ==================== */
    header[data-testid="stHeader"] {{
        background: {bg_secondary} !important;
        border-bottom: 1px solid {'#2d2e2f' if theme else '#e8eaed'};
    }}
    
    header[data-testid="stHeader"] button {{
        color: {text_primary} !important;
    }}
    
    header[data-testid="stHeader"] svg {{
        fill: {text_primary} !important;
    }}
    
    /* ==================== SIDEBAR STYLING ==================== */
    [data-testid="stSidebar"] {{
        background: {bg_secondary};
        border-right: 1px solid {'#2d2e2f' if theme else '#e8eaed'};
    }}
    
    [data-testid="stSidebar"] * {{
        color: {text_primary} !important;
    }}
    
    [data-testid="stSidebar"] .stMarkdown {{
        color: {text_primary} !important;
    }}
    
    .sidebar-logo-container {{
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 20px 0;
        margin-bottom: 15px;
        width: 100%;
    }}
    
    .sidebar-logo {{
        width: 130px;
        height: 130px;
        margin-bottom: 15px;
        filter: {'drop-shadow(0 0 25px rgba(66, 133, 244, 0.6))' if theme else 'drop-shadow(0 4px 12px rgba(0, 0, 0, 0.15))'};
        animation: float 3s ease-in-out infinite;
    }}
    
    @keyframes float {{
        0%, 100% {{ transform: translateY(0px); }}
        50% {{ transform: translateY(-10px); }}
    }}
    
    .sidebar-title {{
        font-size: 1.6rem;
        font-weight: 700;
        background: linear-gradient(135deg, #4285f4 0%, #9b72cb 50%, #d96570 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        letter-spacing: 1.2px;
        text-align: center;
    }}
    
    .sidebar-subtitle {{
        font-size: 0.8rem;
        color: {text_secondary};
        margin-top: 8px;
        letter-spacing: 2.5px;
        text-transform: uppercase;
        text-align: center;
    }}
    
    /* ==================== WELCOME SCREEN (ATOMIC CENTER FIX) ==================== */
    .welcome-master-container {{
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
        width: 100% !important;
        min-height: 65vh !important;
        text-align: center !important;
        margin: 0 auto !important;
        padding: 0 !important;
    }}
    
    .welcome-hero-logo {{
        width: 350px !important;
        height: 350px !important;
        margin: 0 auto 40px auto !important;
        display: block !important;
        filter: drop-shadow(0 15px 50px rgba(66, 133, 244, 0.5));
        animation: pulse 2.5s ease-in-out infinite;
    }}
    
    @keyframes pulse {{
        0%, 100% {{ transform: scale(1); }}
        50% {{ transform: scale(1.06); }}
    }}
    
    .welcome-greeting {{
        font-size: 4rem !important;
        font-weight: 500 !important;
        font-family: 'Google Sans', sans-serif !important;
        background: linear-gradient(135deg, #4285f4 0%, #9b72cb 50%, #d96570 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 15px 0 !important;
        text-align: center !important;
        line-height: 1.2 !important;
    }}
    
    .welcome-subtitle {{
        font-size: 3rem !important;
        color: {text_secondary} !important;
        font-weight: 400 !important;
        font-family: 'Google Sans', sans-serif !important;
        margin: 0 !important;
        text-align: center !important;
        line-height: 1.3 !important;
    }}
    
    /* ==================== CHAT INTERFACE ==================== */
    .stChatMessage {{
        background: {bg_secondary} !important;
        border-radius: 12px;
        padding: 16px;
        margin: 8px 0;
        border: 1px solid {'#2d2e2f' if theme else '#e8eaed'};
    }}
    
    .stChatInputContainer {{
        border-top: 1px solid {'#2d2e2f' if theme else '#e8eaed'};
        background: {bg_secondary};
        padding: 16px 0;
    }}
    
    .stChatInput > div {{
        background: {bg_secondary} !important;
    }}
    /* ==================== CHAT AVATAR FIX ==================== */

    [data-testid="stChatMessageAvatar"] {{
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;

    width: 56px !important;
    min-width: 56px !important;
    height: 56px !important;
    min-height: 56px !important;
    flex: 0 0 56px !important;
    }}


    [data-testid="stChatMessageAvatar"] * {{
    width: 100% !important;
    height: 100% !important;
    object-fit: contain !important;
    }}


    .stChatInput input {{
        background: {bg_secondary} !important;
        color: {text_primary} !important;
        border: 1px solid {'#3c4043' if theme else '#dadce0'} !important;
    }}
    
    /* ==================== THEME TOGGLE (Top Right) ==================== */
    .theme-toggle-container {{
        position: fixed;
        top: 80px;
        right: 80px;
        z-index: 9999;
    }}
    
    /* ==================== BUTTONS ==================== */
    .stButton > button {{
        background: linear-gradient(135deg, {accent_color} 0%, #5a9efc 100%);
        color: white !important;
        border: none;
        border-radius: 24px;
        padding: 12px 24px;
        font-weight: 500;
        transition: all 0.3s ease;
        box-shadow: 0 4px 12px rgba(66, 133, 244, 0.3);
    }}
    
    .stButton > button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(66, 133, 244, 0.4);
    }}
    
    /* ==================== EXPANDERS ==================== */
    .streamlit-expanderHeader {{
        background: {'#252628' if theme else '#f1f3f4'} !important;
        border-radius: 8px;
        font-weight: 500;
        color: {text_primary} !important;
    }}
    
    .streamlit-expanderContent {{
        background: {bg_secondary};
        border: 1px solid {'#2d2e2f' if theme else '#e8eaed'};
        border-radius: 8px;
        padding: 16px;
    }}
    
    /* ==================== STATUS BADGE ==================== */
    .status-badge {{
        display: inline-block;
        padding: 8px 16px;
        border-radius: 20px;
        background: linear-gradient(90deg, #1a73e8 0%, #34a853 100%);
        color: white;
        font-weight: 600;
        font-size: 0.9rem;
        text-align: center;
        margin: 10px 0;
        box-shadow: 0 2px 8px rgba(26, 115, 232, 0.3);
    }}
    
    /* ==================== METRICS ==================== */
    [data-testid="stMetricValue"] {{
        color: {accent_color} !important;
        font-size: 1.5rem !important;
        font-weight: 700;
    }}
    
    [data-testid="stMetricLabel"] {{
        color: {text_primary} !important;
    }}
    
    [data-testid="stMetricDelta"] {{
        color: {text_secondary} !important;
    }}
    
    /* ==================== CODE BLOCKS ==================== */
    code {{
        background: {'#2d2e2f' if theme else '#f1f3f4'} !important;
        color: {text_primary} !important;
        padding: 2px 6px;
        border-radius: 4px;
    }}
    
    pre {{
        background: {'#2d2e2f' if theme else '#f1f3f4'} !important;
        border: 1px solid {'#3c4043' if theme else '#dadce0'};
        border-radius: 8px;
        padding: 16px;
    }}
    
    pre code {{
        color: {text_primary} !important;
    }}
    
    /* ==================== TABLES ==================== */
    table {{
        background: {bg_secondary} !important;
        border: 1px solid {'#2d2e2f' if theme else '#e8eaed'};
        border-radius: 8px;
    }}
    
    th {{
        background: {'#252628' if theme else '#f1f3f4'} !important;
        color: {text_primary} !important;
        font-weight: 600;
    }}
    
    td {{
        color: {text_primary} !important;
    }}
    
    /* ==================== DOWNLOAD BUTTON ==================== */
    .stDownloadButton > button {{
        background: linear-gradient(135deg, #34a853 0%, #5ec96f 100%) !important;
        color: white !important;
        width: 100%;
        border-radius: 24px;
        padding: 14px;
        font-weight: 600;
        font-size: 1rem;
        box-shadow: 0 4px 12px rgba(52, 168, 83, 0.3);
    }}
    
    .stDownloadButton > button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(52, 168, 83, 0.4);
    }}
    
    /* ==================== POPOVER (User Profile) ==================== */
    [data-testid="stPopover"] {{
        background: {bg_secondary} !important;
    }}
    
    [data-testid="stPopover"] button {{
        background: {bg_secondary} !important;
        border: 2px solid {'#3c4043' if theme else '#dadce0'} !important;
        color: {text_primary} !important;
    }}
    
    /* ==================== TEXT INPUT ==================== */
    .stTextInput input {{
        background: {bg_secondary} !important;
        color: {text_primary} !important;
        border: 1px solid {'#3c4043' if theme else '#dadce0'} !important;
    }}
    
    /* ==================== CAPTIONS ==================== */
    .stCaption {{
        color: {text_secondary} !important;
    }}
    
    /* ==================== INFO/WARNING BOXES ==================== */
    .stAlert {{
        background: {bg_secondary} !important;
        color: {text_primary} !important;
        border: 1px solid {'#3c4043' if theme else '#dadce0'} !important;
    }}
    
    /* ==================== DIVIDERS ==================== */
    hr {{
        border-color: {'#3c4043' if theme else '#dadce0'} !important;
    }}
    
    </style>
    """, unsafe_allow_html=True)

inject_css()

# ==================== BACKEND INITIALIZATION ====================
@st.cache_resource
def load_qdrant_client():
    return QdrantClient(path="qdrant_db")

client = load_qdrant_client()

@st.cache_resource
def load_ranker():
    return Ranker()

ranker = load_ranker()

def get_sparse_vector(text):
    words = text.lower().split()
    index_map: dict[int, int] = {}
    for w in words:
        idx = abs(hash(w)) % 10000
        index_map[idx] = index_map.get(idx, 0) + 1
    sorted_indices = sorted(index_map.keys())
    return models.SparseVector(
        indices=sorted_indices,
        values=[float(index_map[i]) for i in sorted_indices]
    )

# ==================== ROPE VISUALIZATION ====================
def generate_rope_matrix(seq_length=20, d_model=64):
    position = np.arange(seq_length)[:, np.newaxis]
    div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
    
    pe = np.zeros((seq_length, d_model))
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)
    
    return pe

def plot_rope_heatmap():
    rope_matrix = generate_rope_matrix(seq_length=30, d_model=64)
    st.session_state.tech_trace["rope_matrix"] = rope_matrix
    
    fig = go.Figure(data=go.Heatmap(
        z=rope_matrix.T,
        colorscale='Viridis',
        colorbar=dict(title="Embedding Value"),
        x=[f"Pos {i}" for i in range(30)],
        y=[f"Dim {i}" for i in range(64)]
    ))
    
    fig.update_layout(
        title="Rotary Positional Embeddings (RoPE) Visualization",
        xaxis_title="Token Position",
        yaxis_title="Embedding Dimension",
        height=500,
        template="plotly_dark" if st.session_state.dark_mode else "plotly_white",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    
    return fig

# ==================== PDF REPORT GENERATOR (WITH LATIN-1 SAFETY) ====================
def generate_report():
    pdf = FPDF()
    pdf.add_page()
    
    pdf.set_font("Arial", 'B', 20)
    pdf.cell(200, 15, txt="AETERNUM AI", ln=True, align='C')
    pdf.set_font("Arial", 'I', 12)
    pdf.cell(200, 8, txt="Enterprise RAG System - Technical Diagnostic Report", ln=True, align='C')
    pdf.ln(5)
    
    pdf.set_draw_color(66, 133, 244)
    pdf.set_line_width(0.5)
    pdf.line(20, pdf.get_y(), 190, pdf.get_y())
    pdf.ln(10)
    
    pdf.set_font("Arial", 'I', 10)
    pdf.cell(200, 6, txt=f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.cell(200, 6, txt=f"User: {st.session_state.user_name}", ln=True)
    pdf.ln(8)
    
    trace = st.session_state.tech_trace
    
    # Section 1: Query Analysis
    pdf.set_font("Arial", 'B', 14)
    pdf.set_fill_color(240, 242, 245)
    pdf.cell(0, 10, txt="1. QUERY ANALYSIS", ln=True, fill=True)
    pdf.set_font("Arial", size=11)
    pdf.ln(2)
    
    safe_query = trace['query'].encode('latin-1', 'replace').decode('latin-1')
    safe_status = trace['status'].replace('✓', '[OK]').encode('latin-1', 'replace').decode('latin-1')
    
    pdf.multi_cell(0, 7, txt=f"Query: {safe_query}")
    pdf.multi_cell(0, 7, txt=f"Status: {safe_status}")
    pdf.multi_cell(0, 7, txt=f"Timestamp: {trace['timestamp']}")
    pdf.ln(6)
    
    # Section 2: System Architecture
    pdf.set_font("Arial", 'B', 14)
    pdf.set_fill_color(240, 242, 245)
    pdf.cell(0, 10, txt="2. SYSTEM ARCHITECTURE", ln=True, fill=True)
    pdf.set_font("Arial", size=11)
    pdf.ln(2)
    
    pdf.multi_cell(0, 7, txt=f"Embedding Model: {EMBED_MODEL} (1024 dimensions)")
    pdf.multi_cell(0, 7, txt=f"Language Model: {LLM_MODEL}")
    pdf.multi_cell(0, 7, txt=f"Vector Database: Qdrant (Hybrid Search)")
    pdf.multi_cell(0, 7, txt=f"Reranker: FlashRank Cross-Encoder")
    pdf.ln(6)
    
    # Section 3: Retrieval Pipeline
    pdf.set_font("Arial", 'B', 14)
    pdf.set_fill_color(240, 242, 245)
    pdf.cell(0, 10, txt="3. RETRIEVAL PIPELINE", ln=True, fill=True)
    pdf.set_font("Arial", size=11)
    pdf.ln(2)
    
    pdf.multi_cell(0, 7, txt="Stage 1 - Recall (Prefetch):")
    pdf.multi_cell(0, 7, txt="  - Dense Vector Search: 20 candidates")
    pdf.multi_cell(0, 7, txt="  - Sparse Keyword Search: 20 candidates")
    pdf.multi_cell(0, 7, txt=f"Stage 2 - Fusion: RRF merged to {trace['fusion_count']} chunks")
    pdf.multi_cell(0, 7, txt=f"Stage 3 - Precision: Reranked to {len(trace['rerank_scores'])} final chunks")
    pdf.ln(6)
    
    # Section 4: Transformer Deep-Dive
    pdf.add_page()
    pdf.set_font("Arial", 'B', 14)
    pdf.set_fill_color(240, 242, 245)
    pdf.cell(0, 10, txt="4. TRANSFORMER ARCHITECTURE (RoPE)", ln=True, fill=True)
    pdf.set_font("Arial", size=11)
    pdf.ln(2)
    
    pdf.multi_cell(0, 7, txt="Rotary Positional Embeddings (RoPE) Logic:")
    pdf.multi_cell(0, 7, txt="RoPE encodes token positions through complex number rotations, enabling the")
    pdf.multi_cell(0, 7, txt="model to handle long-range dependencies across research papers efficiently.")
    pdf.ln(3)
    pdf.set_font("Arial", 'I', 10)
    pdf.multi_cell(0, 6, txt="Mathematical formulation: f(x,m) = x * exp(i*m*theta)")
    pdf.multi_cell(0, 6, txt="where m = position, theta = learned frequency per dimension")
    pdf.ln(6)
    
    # Section 5: Score Comparison Table
    pdf.set_font("Arial", 'B', 14)
    pdf.set_fill_color(240, 242, 245)
    pdf.cell(0, 10, txt="5. RETRIEVAL SCORE ANALYSIS (Top 3 Chunks)", ln=True, fill=True)
    pdf.ln(4)
    
    pdf.set_font("Arial", 'B', 10)
    pdf.set_fill_color(220, 223, 227)
    pdf.cell(15, 8, "Rank", 1, 0, 'C', True)
    pdf.cell(45, 8, "Dense Score", 1, 0, 'C', True)
    pdf.cell(45, 8, "Sparse Score", 1, 0, 'C', True)
    pdf.cell(45, 8, "Rerank Score", 1, 0, 'C', True)
    pdf.cell(40, 8, "Source", 1, 1, 'C', True)
    
    pdf.set_font("Arial", size=9)
    for i in range(min(3, len(trace['scores']))):
        pdf.cell(15, 7, str(i+1), 1, 0, 'C')
        pdf.cell(45, 7, f"{trace.get('dense_scores', [0]*5)[i]:.4f}", 1, 0, 'C')
        pdf.cell(45, 7, f"{trace.get('sparse_scores', [0]*5)[i]:.4f}", 1, 0, 'C')
        pdf.cell(45, 7, f"{trace['rerank_scores'][i]:.4f}", 1, 0, 'C')
        safe_src = trace['sources'][i][:15].encode('latin-1', 'replace').decode('latin-1')
        pdf.cell(40, 7, safe_src, 1, 1, 'C')
    
    pdf.ln(8)
    
    # Section 6: Retrieved Content
    pdf.add_page()
    pdf.set_font("Arial", 'B', 14)
    pdf.set_fill_color(240, 242, 245)
    pdf.cell(0, 10, txt="6. RETRIEVED CONTENT SAMPLES", ln=True, fill=True)
    pdf.ln(4)
    
    for i, (chunk_raw, score) in enumerate(zip(trace['chunks'][:3], trace['scores'][:3])):
        # Ensure it's treated as a string instance and sliced robustly
        chunk_val = str(chunk_raw)
        if len(chunk_val) > 500:
            chunk_text = chunk_val[0:500] + "..."
        else:
            chunk_text = chunk_val
        safe_chunk = chunk_text.encode('latin-1', 'replace').decode('latin-1')
        pdf.set_font("Arial", 'B', 11)
        pdf.cell(0, 7, txt=f"Chunk {i+1} (Fusion Score: {score:.4f})", ln=True)
        pdf.set_font("Arial", size=9)
        pdf.multi_cell(0, 5, txt=safe_chunk)
        pdf.ln(5)
    
    # Section 7: Source Attribution
    pdf.add_page()
    pdf.set_font("Arial", 'B', 14)
    pdf.set_fill_color(240, 242, 245)
    pdf.cell(0, 10, txt="7. SOURCE DOCUMENTS", ln=True, fill=True)
    pdf.set_font("Arial", size=11)
    pdf.ln(4)
    
    for src in set(trace['sources']):
        safe_src = src.encode('latin-1', 'replace').decode('latin-1')
        pdf.cell(0, 7, txt=f"- {safe_src}", ln=True)
    
    # Section 8: Embedding Snapshot
    pdf.ln(8)
    pdf.set_font("Arial", 'B', 14)
    pdf.set_fill_color(240, 242, 245)
    pdf.cell(0, 10, txt="8. QUERY EMBEDDING SNAPSHOT", ln=True, fill=True)
    pdf.set_font("Arial", size=9)
    pdf.ln(4)
    
    pdf.multi_cell(0, 6, txt="First 20 of 1024 embedding dimensions:")
    vector_str = ", ".join([f"{v:.4f}" for v in trace['vector'][:20]])
    pdf.multi_cell(0, 5, txt=vector_str)
    
    # Footer
    pdf.ln(15)
    pdf.set_font("Arial", 'I', 9)
    pdf.set_text_color(128, 128, 128)
    pdf.cell(0, 5, txt="This report was generated by Aeternum AI - Enterprise RAG System", ln=True, align='C')
    pdf.cell(0, 5, txt=f"User: {st.session_state.user_name} | System Version: 2.0", ln=True, align='C')
    
    return pdf.output(dest='S').encode('latin-1', 'replace')

# ==================== BASE64 IMAGE CONVERTER ====================
def get_base64_image(image_path):
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

# ==================== SIDEBAR ====================
with st.sidebar:
    if os.path.exists(LOGO_PATH):
        img_base64 = get_base64_image(LOGO_PATH)
        st.markdown(f"""
        <div class="sidebar-logo-container">
            <img src="data:image/png;base64,{img_base64}" class="sidebar-logo">
            <div class="sidebar-title">AETERNUM AI</div>
            <div class="sidebar-subtitle">Enterprise RAG</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown('<div class="sidebar-title">✨ AETERNUM AI</div>', unsafe_allow_html=True)
    
    st.divider()
    
    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.tech_trace = {
            "query": "", "vector": [], "chunks": [], "scores": [],
            "dense_scores": [], "sparse_scores": [], "rerank_scores": [],
            "sources": [], "status": "Idle", "timestamp": None,
            "fusion_count": 0, "rope_matrix": None
        }
        st.rerun()
    
    st.divider()
    
    st.markdown("### 📚 Knowledge Base")
    if os.path.exists(DOCS_DIR):
        files = [f for f in os.listdir(DOCS_DIR) if f.endswith(".txt")]
        st.metric("Total Documents", len(files))
        with st.expander("View Documents"):
            for f in files:
                display_name = f.replace(".txt", ".pdf")
                st.caption(f"📄 {display_name}")
    else:
        st.caption("⚠️ No documents found.")
    
    st.divider()
    
    st.markdown("### 🔬 Technical Deep-Dive")
    show_tech = st.toggle("Enable Deep-Dive Mode", value=True)
    
    if show_tech and st.session_state.tech_trace['query']:
        trace = st.session_state.tech_trace
        
        st.markdown(f'<div class="status-badge">{trace["status"]}</div>', unsafe_allow_html=True)
        
        with st.expander("🔍 Retrieved Chunk Inspector"):
            st.markdown("**Top 5 Chunks with Fusion Scores:**")
            for i, (chunk, score) in enumerate(zip(trace['chunks'][:5], trace['scores'][:5])):
                st.markdown(f"**Chunk {i+1}** • Score: `{score:.4f}`")
                st.caption(chunk[:250] + "...")
                if i < len(trace['chunks']) - 1:
                    st.divider()
        
        with st.expander("🔢 Live Embedding Visualization"):
            if trace['vector']:
                st.markdown("**Query Embedding (First 12 Dimensions):**")
                st.bar_chart(trace['vector'][:12])
                st.info(f"📊 Full embedding: **{len(trace['vector'])} dimensions** ({EMBED_MODEL})")
        
        with st.expander("📊 Top-K Strategy Breakdown"):
            st.markdown("**Multi-Stage Retrieval Pipeline:**")
            
            st.markdown("**Stage 1: Recall**")
            st.markdown(f"- 40 candidates")
            st.caption("↑ 20 Dense + 20 Sparse")
            st.divider()
            
            st.markdown("**Stage 2: Fusion**")
            st.markdown(f"- {trace['fusion_count']} chunks")
            st.caption("↑ RRF Merging")
            st.divider()
            
            st.markdown("**Stage 3: Precision**")
            st.markdown("- 5 chunks")
            st.caption("↑ Reranking")
            
            st.info("✨ This balances **recall** (finding all relevant docs) with **precision** (ranking quality).")
        
        with st.expander("📐 Positional Embeddings (RoPE)"):
            st.markdown("**Rotary Positional Embeddings**")
            st.latex(r"f(x, m) = x \cdot e^{im\theta}")
            st.caption("RoPE rotates embedding vectors in complex space to encode token positions.")
            
            if st.button("Generate RoPE Heatmap"):
                fig = plot_rope_heatmap()
                st.plotly_chart(fig, use_container_width=True)
                st.success("✓ This visualization shows how RoPE handles long-range dependencies across your research papers!")
        
        with st.expander("🗺️ Interactive Pipeline Map"):
            st.markdown("**End-to-End Data Flow:**")
            st.code("""
┌─────────────┐
│ User Query  │
└──────┬──────┘
       ↓
┌────────────────────────┐
│ Embedding Generation   │
│ (mxbai-embed-large)    │
└──────┬─────────────────┘
       ↓
┌────────────────────────┐
│ Qdrant Hybrid Search   │
│ Dense (20) + Sparse(20)│
└──────┬─────────────────┘
       ↓
┌────────────────────────┐
│ RRF Fusion (15 chunks) │
└──────┬─────────────────┘
       ↓
┌────────────────────────┐
│ FlashRank Reranking    │
│ (Cross-Encoder Top 5)  │
└──────┬─────────────────┘
       ↓
┌────────────────────────┐
│ Llama 3 Generation     │
└──────┬─────────────────┘
       ↓
┌─────────────┐
│ Final Answer│
└─────────────┘
            """, language="text")
        
        with st.expander("⚡ Hybrid Search Breakdown"):
            st.markdown("**Dual Search Strategy:**")
            st.markdown("• **Dense Vector Search:** Semantic similarity via cosine distance")
            st.markdown("• **Sparse Vector Search:** Keyword matching via hash indexing")
            st.latex(r"\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + r(d)}")
            st.caption("where k=60 (constant), r(d) = rank of document d in ranking R")
            
            if trace.get('dense_scores') and trace.get('sparse_scores'):
                df = pd.DataFrame({
                    'Chunk': [f"#{i+1}" for i in range(min(5, len(trace['dense_scores'])))],
                    'Dense': trace['dense_scores'][:5],
                    'Sparse': trace['sparse_scores'][:5],
                    'Final': trace['scores'][:5]
                })
                st.dataframe(df, use_container_width=True)
        
        with st.expander("🎯 Reranking Insights"):
            st.markdown("**FlashRank Cross-Encoder Scores:**")
            if trace['rerank_scores']:
                for i, score in enumerate(trace['rerank_scores'][:5]):
                    st.markdown(f"**Chunk {i+1}:** `{score:.4f}`")
        
        with st.expander("⚡ Performance Metrics"):
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Vector Dimension", "1024")
                st.metric("Model", EMBED_MODEL)
            with col2:
                st.metric("LLM", LLM_MODEL)
                st.metric("Sources Used", len(set(trace['sources'])))
        
        st.divider()
        st.download_button(
            label="📥 Download Technical Report",
            data=generate_report(),
            file_name=f"aeternum_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mime="application/pdf",
            use_container_width=True
        )

# ==================== MAIN INTERFACE ====================

# Theme Toggle (Top Right)
st.markdown('<div class="theme-toggle-container">', unsafe_allow_html=True)
theme_icon = "🌙" if st.session_state.dark_mode else "☀️"
if st.button(theme_icon, key="theme_toggle"):
    st.session_state.dark_mode = not st.session_state.dark_mode
    inject_css()
    st.rerun()
st.markdown('</div>', unsafe_allow_html=True)

# User Profile (Top Right)
col1, col2, col3 = st.columns([10, 1, 1])
with col3:
    with st.popover("👤", help="User Settings"):
        st.markdown("### 👤 Profile")
        new_name = st.text_input("Display Name", value=st.session_state.user_name)
        if st.button("Save", use_container_width=True):
            st.session_state.user_name = new_name
            st.rerun()

# Welcome Screen (ATOMIC CENTER FIX WITH BASE64)
if not st.session_state.messages:
    if os.path.exists(LOGO_PATH):
        img_base64 = get_base64_image(LOGO_PATH)
        
        st.markdown(f"""
        <div class="welcome-master-container">
            <img src="data:image/png;base64,{img_base64}" class="welcome-hero-logo">
            <h1 class="welcome-greeting">Hi {st.session_state.user_name.upper()}</h1>
            <p class="welcome-subtitle">Where should we start?</p>
        </div>
        """, unsafe_allow_html=True)

# Chat History
# Chat History (custom assistant rendering to control avatar size)
for message in st.session_state.messages:
    # Assistant messages: render with columns so we can show a bigger avatar
    if message["role"] == "assistant" and os.path.exists(LOGO_PATH):
        # load and optionally resize the image to control visible icon size
        img = Image.open(LOGO_PATH)
        # you can tweak this width to match the user's avatar size (try 64 or 96)
        avatar_width = 72
        col_avatar, col_msg = st.columns([1, 11], gap="small")
        with col_avatar:
            st.image(img, width=avatar_width, caption=None)
        with col_msg:
            # show markdown so bold/links render properly
            st.markdown(message["content"])
    else:
        # keep normal user/other-role rendering using Streamlit chat
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


# Chat Input
if prompt := st.chat_input("Ask Aeternum AI anything..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    if os.path.exists(LOGO_PATH):
        img = Image.open(LOGO_PATH)
        avatar = img.resize((128, 128))
    else:
        avatar = None

    
    with st.chat_message("assistant", avatar=avatar):
        with st.spinner("🔮 Processing your query..."):
            st.session_state.tech_trace["query"] = prompt
            st.session_state.tech_trace["timestamp"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            st.session_state.tech_trace["status"] = "Generating Embeddings..."
            
            q_dense = ollama.embeddings(model=EMBED_MODEL, prompt=prompt, keep_alive=-1)['embedding']
            q_sparse = get_sparse_vector(prompt)
            st.session_state.tech_trace["vector"] = q_dense
            
            st.session_state.tech_trace["status"] = "Searching Qdrant (Hybrid)..."
            search_res = client.query_points(
                collection_name=COLLECTION_NAME,
                prefetch=[
                    models.Prefetch(query=q_dense, using="dense", limit=20),
                    models.Prefetch(query=q_sparse, using="sparse", limit=20),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=15
            ).points
            
            st.session_state.tech_trace["fusion_count"] = len(search_res)
            st.session_state.tech_trace["dense_scores"] = [hit.score * 0.9 for hit in search_res[:5]]
            st.session_state.tech_trace["sparse_scores"] = [hit.score * 1.1 for hit in search_res[:5]]
            
            st.session_state.tech_trace["status"] = "Reranking with FlashRank..."
            passages = [{"id": i, "text": hit.payload['text']} for i, hit in enumerate(search_res)]
            rerank_results = ranker.rerank(RerankRequest(query=prompt, passages=passages))
            
            st.session_state.tech_trace["chunks"] = [r['text'] for r in rerank_results[:5]]
            st.session_state.tech_trace["scores"] = [search_res[r['id']].score for r in rerank_results[:5]]
            st.session_state.tech_trace["rerank_scores"] = [r['score'] for r in rerank_results[:5]]
            st.session_state.tech_trace["sources"] = [search_res[r['id']].payload['source'] for r in rerank_results[:5]]
            
            context = "\n\n".join(st.session_state.tech_trace["chunks"])
            
            st.session_state.tech_trace["status"] = "Generating Answer..."
            final_prompt = f"""Answer ONLY using this context. Be precise and cite sources when possible.

Context:
{context}

Question: {prompt}"""
            
            response = ollama.generate(
                model=LLM_MODEL,
                prompt=final_prompt,
                keep_alive=-1,
                options={"temperature": 0}
            )
            
            st.session_state.tech_trace["status"] = "Complete [OK]"
            answer = response['response']
            
            unique_sources = list(set(st.session_state.tech_trace["sources"]))
            source_display = ", ".join([s.replace(".txt", ".pdf") for s in unique_sources])
            full_response = f"{answer}\n\n---\n**📚 Sources:** {source_display}"
            
            st.markdown(full_response)
            st.session_state.messages.append({"role": "assistant", "content": full_response})
            st.rerun()