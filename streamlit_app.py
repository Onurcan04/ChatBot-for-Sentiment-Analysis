"""Streamlit interface for the sentiment analysis chatbot."""

from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path
from typing import Iterable

import altair as alt
import pandas as pd
import streamlit as st

from app.chatbot import build_reply, label_to_tr, summarize_conversation
from app.database import clear_messages, fetch_messages, init_db, save_batch, save_message, update_feedback, add_to_dataset
from app.sentiment import SentimentResult, analyze_many, analyze_sentiment, reload_ml_model, get_word_sentiments
from app.train_model import train_sentiment_model


st.set_page_config(
    page_title="Sentiment Analysis Studio",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

LABEL_COLORS = {
    "Pozitif": "#10b981",
    "Notr": "#64748b",
    "Negatif": "#ef4444",
}

SCORE_DOMAIN = ["Negatif", "Notr", "Pozitif"]


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@400;500;700&display=swap');

        :root {
            --bg-color: #070913;
            --surface-color: rgba(13, 18, 36, 0.45);
            --surface-hover: rgba(18, 25, 51, 0.6);
            --border-color: rgba(255, 255, 255, 0.06);
            --border-glow: rgba(0, 242, 254, 0.25);
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --accent-primary: #00f2fe;
            --accent-secondary: #7928ca;
            --accent-glow: rgba(0, 242, 254, 0.35);
            --success: #10b981;
            --danger: #ef4444;
        }

        /* Global overrides */
        .stApp {
            background: radial-gradient(circle at 50% 0%, #111029 0%, #070913 70%) !important;
            color: var(--text-primary);
            font-family: 'Outfit', sans-serif !important;
        }

        /* Scrollbar customization */
        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }
        ::-webkit-scrollbar-track {
            background: rgba(255, 255, 255, 0.01);
        }
        ::-webkit-scrollbar-thumb {
            background: rgba(255, 255, 255, 0.08);
            border-radius: 4px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: var(--accent-primary);
        }

        .main .block-container {
            max-width: 1280px;
            padding-top: 2rem;
            padding-bottom: 4rem;
        }

        /* Typography */
        h1, h2, h3, h4, h5, h6 {
            font-family: 'Space Grotesk', sans-serif !important;
            font-weight: 700 !important;
            color: var(--text-primary) !important;
            letter-spacing: -0.5px;
        }

        /* Glassmorphism Panels */
        .panel, .hero-band, .panel-muted {
            background: var(--surface-color) !important;
            backdrop-filter: blur(20px) !important;
            -webkit-backdrop-filter: blur(20px) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 20px !important;
            padding: 1.75rem !important;
            box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.5) !important;
            transition: all 0.4s cubic-bezier(0.16, 1, 0.3, 1) !important;
            margin-bottom: 1.5rem !important;
        }

        .panel:hover {
            background: var(--surface-hover) !important;
            border-color: rgba(0, 242, 254, 0.35) !important;
            box-shadow: 0 12px 40px 0 rgba(0, 242, 254, 0.12) !important;
            transform: translateY(-3px);
        }

        /* Hero Band specific */
        .hero-band {
            background: linear-gradient(135deg, rgba(0, 242, 254, 0.07) 0%, rgba(121, 40, 202, 0.07) 100%) !important;
            border-color: rgba(0, 242, 254, 0.25) !important;
            box-shadow: 0 0 30px 0 rgba(0, 242, 254, 0.05) !important;
        }

        .eyebrow {
            color: var(--accent-primary);
            font-size: 0.85rem;
            font-weight: 700;
            letter-spacing: 0.15em;
            text-transform: uppercase;
            margin-bottom: 0.5rem;
            text-shadow: 0 0 10px rgba(0, 242, 254, 0.3);
        }

        .app-title {
            font-size: 2.8rem !important;
            line-height: 1.2;
            margin: 0 !important;
            background: linear-gradient(to right, #00f2fe, #4facfe, #7928ca);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-family: 'Space Grotesk', sans-serif !important;
        }

        .app-subtitle {
            color: var(--text-secondary);
            font-size: 1.15rem;
            line-height: 1.6;
            margin-top: 0.5rem;
            max-width: 800px;
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #03050a 0%, #0c0f1d 100%) !important;
            border-right: 1px solid var(--border-color) !important;
        }

        section[data-testid="stSidebar"] .stMarkdown h1, 
        section[data-testid="stSidebar"] .stMarkdown h2,
        section[data-testid="stSidebar"] .stMarkdown h3 {
            background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-family: 'Space Grotesk', sans-serif !important;
            font-weight: 700 !important;
            text-shadow: 0 0 15px rgba(0, 242, 254, 0.15) !important;
            margin-top: 1.5rem !important;
        }

        section[data-testid="stSidebar"] hr {
            border: none !important;
            height: 1px !important;
            background: linear-gradient(90deg, rgba(255,255,255,0.01) 0%, rgba(255,255,255,0.08) 50%, rgba(255,255,255,0.01) 100%) !important;
            margin: 1.5rem 0 !important;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] {
            background: rgba(255, 255, 255, 0.02) !important;
            border: 1px solid rgba(255, 255, 255, 0.05) !important;
            border-radius: 12px !important;
            padding: 8px !important;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            color: #94a3b8 !important;
            font-weight: 500 !important;
            font-size: 0.9rem !important;
            padding: 6px 12px !important;
            transition: all 0.2s ease !important;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            color: #00f2fe !important;
            background: rgba(0, 242, 254, 0.05) !important;
            border-radius: 8px !important;
        }

        section[data-testid="stSidebar"] code {
            background: rgba(13, 18, 36, 0.6) !important;
            border: 1px solid rgba(255, 255, 255, 0.04) !important;
            border-left: 3px solid #00f2fe !important;
            border-radius: 8px !important;
            color: #cbd5e1 !important;
            font-family: 'Space Grotesk', monospace !important;
            font-size: 0.8rem !important;
            padding: 8px 12px !important;
            display: block !important;
            margin-bottom: 8px !important;
            line-height: 1.4 !important;
        }

        section[data-testid="stSidebar"] button {
            font-size: 0.85rem !important;
            background: rgba(239, 68, 68, 0.05) !important;
            border: 1px solid rgba(239, 68, 68, 0.15) !important;
            color: #f87171 !important;
            width: 100% !important;
            border-radius: 10px !important;
            padding: 0.5rem 1rem !important;
            transition: all 0.2s ease !important;
        }

        section[data-testid="stSidebar"] button:hover {
            background: rgba(239, 68, 68, 0.12) !important;
            border-color: #ef4444 !important;
            color: #ffffff !important;
            box-shadow: 0 4px 12px rgba(239, 68, 68, 0.15) !important;
            transform: translateY(-1px) !important;
        }

        .sidebar-info-card {
            background: rgba(255, 255, 255, 0.02) !important;
            border: 1px solid rgba(255, 255, 255, 0.05) !important;
            border-radius: 12px !important;
            padding: 12px !important;
            font-size: 0.85rem !important;
            color: #94a3b8 !important;
            line-height: 1.6 !important;
        }

        .sidebar-info-card strong {
            color: #00f2fe !important;
        }

        /* Metrics */
        div[data-testid="stMetric"] {
            background: rgba(13, 18, 36, 0.35) !important;
            backdrop-filter: blur(12px) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 16px !important;
            padding: 1.25rem !important;
            transition: all 0.3s ease !important;
            box-shadow: 0 8px 24px rgba(0,0,0,0.2) !important;
        }

        div[data-testid="stMetric"]:hover {
            border-color: rgba(0, 242, 254, 0.25) !important;
            background: rgba(18, 25, 51, 0.45) !important;
            transform: translateY(-2px);
        }

        div[data-testid="stMetricLabel"] {
            color: var(--text-secondary) !important;
            font-size: 0.95rem !important;
            font-weight: 500 !important;
        }

        div[data-testid="stMetricValue"] {
            color: var(--text-primary) !important;
            font-size: 2rem !important;
            font-weight: 700 !important;
            background: linear-gradient(to right, #ffffff, #cbd5e1);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        /* Sentiment Pills */
        .sentiment-pill {
            display: inline-flex;
            align-items: center;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 999px;
            padding: 0.35rem 0.85rem;
            font-size: 0.85rem;
            font-weight: 600;
            color: var(--text-primary);
            background: rgba(255, 255, 255, 0.03);
            white-space: nowrap;
            transition: all 0.2s ease;
        }

        .pill-positive {
            border-color: rgba(16, 185, 129, 0.4);
            color: #34d399;
            background: rgba(16, 185, 129, 0.08);
            box-shadow: 0 0 10px rgba(16, 185, 129, 0.1);
        }

        .pill-neutral {
            border-color: rgba(148, 163, 185, 0.4);
            color: #cbd5e1;
            background: rgba(148, 163, 185, 0.08);
        }

        .pill-negative {
            border-color: rgba(239, 68, 68, 0.4);
            color: #f87171;
            background: rgba(239, 68, 68, 0.08);
            box-shadow: 0 0 10px rgba(239, 68, 68, 0.1);
        }

        /* Inputs and Textareas */
        .stTextArea textarea {
            background: rgba(8, 11, 22, 0.8) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 16px !important;
            color: var(--text-primary) !important;
            padding: 1rem !important;
            transition: all 0.3s ease !important;
        }

        .stTextArea textarea:focus {
            border-color: var(--accent-primary) !important;
            box-shadow: 0 0 0 3px rgba(0, 242, 254, 0.15) !important;
        }

        /* Buttons */
        .stButton>button {
            border-radius: 12px !important;
            font-weight: 600 !important;
            padding: 0.6rem 1.5rem !important;
            transition: all 0.3s cubic-bezier(0.16, 1, 0.3, 1) !important;
        }

        .stButton>button[kind="primary"] {
            background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%) !important;
            border: none !important;
            color: #04060b !important;
            box-shadow: 0 4px 15px rgba(0, 242, 254, 0.25) !important;
        }

        .stButton>button[kind="primary"]:hover {
            transform: translateY(-2px) scale(1.02);
            box-shadow: 0 6px 20px rgba(0, 242, 254, 0.45) !important;
        }

        .stButton>button[kind="secondary"] {
            background: rgba(255, 255, 255, 0.03) !important;
            border: 1px solid var(--border-color) !important;
            color: var(--text-primary) !important;
        }

        .stButton>button[kind="secondary"]:hover {
            background: rgba(255, 255, 255, 0.08) !important;
            border-color: var(--accent-primary) !important;
            transform: translateY(-1px);
        }

        /* Tabs styling matching modern web apps */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background: rgba(8, 11, 22, 0.6) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 14px;
            padding: 6px !important;
        }

        .stTabs [data-baseweb="tab"] {
            background: transparent !important;
            border: none !important;
            border-radius: 10px !important;
            color: var(--text-secondary) !important;
            padding: 0.6rem 1.2rem !important;
            font-weight: 600 !important;
            font-family: 'Space Grotesk', sans-serif !important;
            transition: all 0.2s ease !important;
        }

        .stTabs [data-baseweb="tab"]:hover {
            color: var(--text-primary) !important;
            background: rgba(255, 255, 255, 0.03) !important;
        }

        .stTabs [data-baseweb="tab"][aria-selected="true"] {
            background: linear-gradient(135deg, rgba(0, 242, 254, 0.15) 0%, rgba(121, 40, 202, 0.15) 100%) !important;
            border: 1px solid rgba(0, 242, 254, 0.25) !important;
            color: var(--accent-primary) !important;
        }

        .stTabs [data-baseweb="tab-border-none"] {
            display: none !important;
        }

        /* Chat Messages */
        .stChatMessage {
            background: rgba(13, 18, 36, 0.3) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 16px !important;
            margin-bottom: 1rem !important;
            padding: 1.25rem !important;
            box-shadow: 0 4px 20px rgba(0,0,0,0.15) !important;
        }

        .stChatMessage[data-testid="stChatMessageUser"] {
            background: rgba(0, 242, 254, 0.04) !important;
            border-color: rgba(0, 242, 254, 0.12) !important;
        }

        /* Section Kicker */
        .section-kicker {
            color: var(--text-secondary);
            font-size: 0.95rem;
            margin-top: -0.5rem;
            margin-bottom: 1.5rem;
        }

        /* Insight Rows */
        .insight-row {
            display: grid;
            grid-template-columns: 160px 1fr;
            gap: 0.75rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.04);
            padding: 0.85rem 0;
            align-items: center;
        }

        .insight-row:last-child {
            border-bottom: 0;
        }

        .insight-label {
            color: var(--text-secondary);
            font-size: 0.9rem;
            font-weight: 500;
        }

        .insight-value {
            color: var(--text-primary);
            font-size: 0.95rem;
            font-weight: 600;
        }

        .highlight-pos {
            background-color: rgba(16, 185, 129, 0.12) !important;
            color: #34d399 !important;
            border: 1px solid rgba(16, 185, 129, 0.25) !important;
            box-shadow: 0 0 12px rgba(16, 185, 129, 0.1) !important;
            border-radius: 6px !important;
            padding: 2px 6px !important;
            font-weight: 600 !important;
            display: inline-block;
        }

        .highlight-neg {
            background-color: rgba(239, 68, 68, 0.12) !important;
            color: #f87171 !important;
            border: 1px solid rgba(239, 68, 68, 0.25) !important;
            box-shadow: 0 0 12px rgba(239, 68, 68, 0.1) !important;
            border-radius: 6px !important;
            padding: 2px 6px !important;
            font-weight: 600 !important;
            display: inline-block;
        </style>
        """,
        unsafe_allow_html=True,
    )


def rows_to_frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame

    frame["created_at"] = pd.to_datetime(frame["created_at"])
    frame["sentiment"] = frame["label"].map(label_to_tr)
    frame["source_name"] = frame["source"].map({"chat": "Sohbet", "batch": "CSV"}).fillna(frame["source"])
    return frame.sort_values("created_at")


def pill_class(label: str) -> str:
    if label == "positive":
        return "pill-positive"
    if label == "negative":
        return "pill-negative"
    return "pill-neutral"


def sentiment_pill(label: str, score: float | None = None) -> str:
    label_name = label_to_tr(label)
    score_text = "" if score is None else f" | skor {score:.2f}"
    return f"<span class='sentiment-pill {pill_class(label)}'>{label_name}{score_text}</span>"


def render_header(rows: list[dict[str, object]]) -> None:
    summary = summarize_conversation(rows)
    total = summary["total"]
    average_score = float(summary["average_score"])
    dominant = label_to_tr(str(summary["dominant_label"]))

    st.markdown(
        f"""
        <div class="hero-band">
            <div class="eyebrow">Bitirme Projesi Paneli</div>
            <h1 class="app-title">Sentiment Analysis Studio</h1>
            <div class="app-subtitle">
                Sohbet botu, tekil metin analizi, CSV toplu analizi ve kontrol paneli tek bir arayüzde toplandı.
                Mevcut motor, TextBlob sonucunu Türkçe/İngilizce duygu sözlüğüyle destekler.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Toplam Analiz", total)
    col2.metric("Ortalama Skor", f"{average_score:.2f}")
    col3.metric("Baskın Duygu", dominant)
    col4.metric("Model", "Hybrid v1")


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div style="margin-bottom: 1.5rem; border-bottom: 1px solid rgba(255,255,255,0.05); padding-bottom: 1rem;">
                <div style="font-size: 0.75rem; font-weight: 700; letter-spacing: 0.15em; color: #00f2fe; text-transform: uppercase; margin-bottom: 0.25rem;">Yönetim Arayüzü</div>
                <h2 style="margin: 0; font-size: 1.75rem; font-family: 'Space Grotesk', sans-serif; font-weight: 700; background: linear-gradient(to right, #00f2fe, #4facfe); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">Kontrol Paneli</h2>
                <div style="font-size: 0.85rem; color: #64748b; margin-top: 0.25rem;">Yerel Demo & Geliştirici Ortamı</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("<div style='font-size: 0.95rem; font-weight: 600; color: #cbd5e1; margin-bottom: 0.5rem;'>Model Seçimi</div>", unsafe_allow_html=True)
        active_model = st.session_state.get("model_type", "hybrid")
        selected_model = st.radio(
            "Aktif NLP Modeli",
            options=["hybrid", "ml"],
            format_func=lambda x: "Hibrit (Sözlük + TextBlob)" if x == "hybrid" else "Makine Öğrenmesi (TF-IDF + LR)",
            index=0 if active_model == "hybrid" else 1,
            key="model_type_radio_sidebar",
            label_visibility="collapsed"
        )
        if selected_model != active_model:
            st.session_state.model_type = selected_model
            st.rerun()

        st.divider()
        st.markdown("<div style='font-size: 0.95rem; font-weight: 600; color: #cbd5e1; margin-bottom: 0.75rem;'>Model Bilgisi</div>", unsafe_allow_html=True)
        model_name = "Hibrit Kural Tabanlı" if selected_model == 'hybrid' else 'Makine Öğrenmesi (TF-IDF + LR)'
        st.markdown(
            f"""
            <div class="sidebar-info-card">
                <div style="margin-bottom: 6px;">🟢 Aktif: <strong>{model_name}</strong></div>
                <div style="margin-bottom: 6px;">💾 Kayıt: <strong>SQLite Kalıcı Veritabanı</strong></div>
                <div>📂 Kaynak: <strong>Sohbet & CSV Analizleri</strong></div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.divider()
        st.markdown("<div style='font-size: 0.95rem; font-weight: 600; color: #cbd5e1; margin-bottom: 0.75rem;'>Örnek Mesajlar</div>", unsafe_allow_html=True)
        st.code("Bugün harika hissediyorum.", language="text")
        st.code("Bu deneyim kötü ve yorucuydu.", language="text")
        st.code("Film fena değildi.", language="text")

        st.divider()
        st.markdown("<div style='font-size: 0.95rem; font-weight: 600; color: #cbd5e1; margin-bottom: 0.75rem;'>Veri Yönetimi</div>", unsafe_allow_html=True)
        if st.button("Sohbet Kayıtlarını Temizle", width="stretch"):
            clear_messages(source="chat")
            st.success("Sohbet kayıtları temizlendi.")
            st.rerun()

        if st.button("Tüm Kayıtlarını Temizle", width="stretch"):
            clear_messages()
            st.success("Tüm kayıtlar temizlendi.")
            st.rerun()


def highlight_text(text: str, model_type: str = "hybrid") -> str:
    import re
    word_scores = get_word_sentiments(text, model_type)
    if not word_scores:
        return text
    
    words = text.split()
    highlighted_words = []
    
    score_map = {}
    for w, s in word_scores:
        score_map[w.lower()] = s
        
    for word in words:
        clean_w = re.sub(r"[^\w\s]", "", word).lower()
        score = score_map.get(clean_w, 0.0)
        
        if score > 0.15:
            highlighted_words.append(f"<span class='highlight-pos'>{word}</span>")
        elif score < -0.15:
            highlighted_words.append(f"<span class='highlight-neg'>{word}</span>")
        else:
            highlighted_words.append(word)
            
    return " ".join(highlighted_words)


def render_result_details(result: SentimentResult) -> None:
    terms = ", ".join(result.matched_terms) if result.matched_terms else "Eşleşen kelime yok"
    model_type = st.session_state.get("model_type", "hybrid")
    highlighted = highlight_text(result.text, model_type)
    
    st.markdown(
        f"""
        <div class="panel-muted">
            <div style="margin-bottom: 1rem; border-bottom: 1px solid rgba(255,255,255,0.05); padding-bottom: 0.75rem;">
                <div class="insight-label" style="margin-bottom: 0.25rem;">Vurgulanan Metin Analizi</div>
                <div style="font-size: 1.05rem; line-height: 1.6; color: var(--text-primary);">{highlighted}</div>
            </div>
            <div class="insight-row">
                <div class="insight-label">Duygu Sınıfı</div>
                <div class="insight-value">{sentiment_pill(result.label, result.score)}</div>
            </div>
            <div class="insight-row">
                <div class="insight-label">Güven</div>
                <div class="insight-value">{result.confidence:.2f}</div>
            </div>
            <div class="insight-row">
                <div class="insight-label">Öznellik</div>
                <div class="insight-value">{result.subjectivity:.2f}</div>
            </div>
            <div class="insight-row">
                <div class="insight-label">TextBlob Skoru</div>
                <div class="insight-value">{result.textblob_score:.2f}</div>
            </div>
            <div class="insight-row">
                <div class="insight-label">Sözlük Skoru</div>
                <div class="insight-value">{result.lexicon_score:.2f}</div>
            </div>
            <div class="insight-row">
                <div class="insight-label">Eşleşen Terimler</div>
                <div class="insight-value">{terms}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(max(0.0, min(1.0, result.confidence)), text="Model Güveni")


def render_chat_and_analysis() -> None:
    st.subheader("Sohbet ve Analiz")
    st.markdown(
        "<div class='section-kicker'>Bot ile sohbet edebilir veya tekil metin analizi yapabilirsiniz.</div>",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1.2, 0.8], gap="large")

    with col1:
        st.markdown("### Canlı Sohbet")
        recent_chat = list(reversed(fetch_messages(limit=5, source="chat")))
        if not recent_chat:
            st.info("Henüz sohbet kaydı yok.")

        for row in recent_chat:
            with st.chat_message("user"):
                model_type = st.session_state.get("model_type", "hybrid")
                highlighted = highlight_text(str(row["user_message"]), model_type)
                st.markdown(highlighted, unsafe_allow_html=True)
            with st.chat_message("assistant"):
                st.write(row["bot_reply"])
                st.markdown(
                    sentiment_pill(str(row["label"]), float(row["score"])),
                    unsafe_allow_html=True,
                )
                
                # Geri bildirim butonları
                if row.get("feedback"):
                    feedback_text = "👍 Doğru" if row["feedback"] == "correct" else "👎 Yanlış"
                    st.caption(f"Geri bildiriminiz: {feedback_text}")
                else:
                    col_btn1, col_btn2, _ = st.columns([0.1, 0.1, 0.8])
                    if col_btn1.button("👍", key=f"pos_{row['id']}"):
                        update_feedback(row["id"], "correct")
                        st.rerun()
                    if col_btn2.button("👎", key=f"neg_{row['id']}"):
                        st.session_state[f"show_correction_{row['id']}"] = True
                        st.rerun()
                
                if st.session_state.get(f"show_correction_{row['id']}"):
                    st.markdown("<div style='font-size: 0.85rem; font-weight: 600; color: var(--text-secondary); margin-bottom: 0.25rem;'>Doğru Duygu Etiketi Seçin:</div>", unsafe_allow_html=True)
                    cols_corr = st.columns([0.33, 0.33, 0.34])
                    
                    if cols_corr[0].button("Pozitif 🟢", key=f"corr_pos_{row['id']}", width="stretch"):
                        update_feedback(row["id"], "incorrect")
                        add_to_dataset(str(row["user_message"]), "positive")
                        st.session_state[f"show_correction_{row['id']}"] = False
                        st.rerun()
                        
                    if cols_corr[1].button("Negatif 🔴", key=f"corr_neg_{row['id']}", width="stretch"):
                        update_feedback(row["id"], "incorrect")
                        add_to_dataset(str(row["user_message"]), "negative")
                        st.session_state[f"show_correction_{row['id']}"] = False
                        st.rerun()
                        
                    if cols_corr[2].button("Nötr ⚪", key=f"corr_neu_{row['id']}", width="stretch"):
                        update_feedback(row["id"], "incorrect")
                        add_to_dataset(str(row["user_message"]), "neutral")
                        st.session_state[f"show_correction_{row['id']}"] = False
                        st.rerun()

        prompt = st.chat_input("Mesajınızı yazın...")
        if prompt:
            model_type = st.session_state.get("model_type", "hybrid")
            result = analyze_sentiment(prompt, model_type=model_type)
            reply = build_reply(result)
            save_message(prompt, reply, result, source="chat")
            st.rerun()

    with col2:
        st.markdown("### Hızlı Analiz")
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        text = st.text_area(
            "Analiz Edilecek Metin",
            value=st.session_state.get("draft_text", ""),
            height=120,
            placeholder="Örnek: Bugün proje sunumu çok iyi geçti...",
        )
        actions = st.columns([1, 1])
        analyze_clicked = actions[0].button("Analiz Et", type="primary", width="stretch")
        save_clicked = actions[1].button("Kaydet", width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

        if analyze_clicked and text.strip():
            model_type = st.session_state.get("model_type", "hybrid")
            result = analyze_sentiment(text, model_type=model_type)
            st.session_state.last_analysis_text = text
            st.session_state.last_analysis = result

        if save_clicked:
            result = st.session_state.get("last_analysis")
            original_text = st.session_state.get("last_analysis_text", text)
            if result and str(original_text).strip():
                reply = build_reply(result)
                save_message(str(original_text), reply, result, source="chat")
                st.success("Analiz sohbet geçmişine kaydedildi.")
            else:
                st.warning("Kaydetmeden önce metni analiz edin.")

        result = st.session_state.get("last_analysis")
        if result:
            st.markdown("#### Analiz Sonucu")
            render_result_details(result)
            st.markdown("**Bot Yanıtı**")
            st.info(build_reply(result))


def chart_sentiment_counts(frame: pd.DataFrame) -> alt.Chart:
    counts = frame["sentiment"].value_counts().rename_axis("sentiment").reset_index(name="count")
    return (
        alt.Chart(counts)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
        .encode(
            x=alt.X("sentiment:N", title="Duygu", sort=SCORE_DOMAIN),
            y=alt.Y("count:Q", title="Adet"),
            color=alt.Color(
                "sentiment:N",
                scale=alt.Scale(domain=list(LABEL_COLORS.keys()), range=list(LABEL_COLORS.values())),
                legend=None,
            ),
            tooltip=["sentiment", "count"],
        )
        .properties(height=280)
    )


def chart_score_timeline(frame: pd.DataFrame) -> alt.Chart:
    return (
        alt.Chart(frame)
        .mark_line(point=True, strokeWidth=2)
        .encode(
            x=alt.X("created_at:T", title="Zaman"),
            y=alt.Y("score:Q", title="Skor", scale=alt.Scale(domain=[-1, 1])),
            color=alt.Color(
                "sentiment:N",
                scale=alt.Scale(domain=list(LABEL_COLORS.keys()), range=list(LABEL_COLORS.values())),
                legend=alt.Legend(title="Duygu"),
            ),
            tooltip=[
                alt.Tooltip("created_at:T", title="Zaman"),
                alt.Tooltip("sentiment:N", title="Duygu"),
                alt.Tooltip("score:Q", title="Skor", format=".2f"),
                alt.Tooltip("user_message:N", title="Mesaj"),
            ],
        )
        .properties(height=280)
    )


def render_dashboard() -> None:
    st.subheader("Kontrol Paneli")
    st.markdown(
        "<div class='section-kicker'>Kaydedilen tüm analizlerin dağılımını ve zaman serisini izleyin.</div>",
        unsafe_allow_html=True,
    )

    rows = fetch_messages(limit=None)
    frame = rows_to_frame(rows)
    if frame.empty:
        st.info("Kontrol paneli için henüz kayıt yok.")
        return

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.altair_chart(chart_sentiment_counts(frame), use_container_width=True)
    with col2:
        st.altair_chart(chart_score_timeline(frame), use_container_width=True)

    most_positive = frame.sort_values("score", ascending=False).iloc[0]
    most_negative = frame.sort_values("score", ascending=True).iloc[0]
    latest = frame.sort_values("created_at", ascending=False).iloc[0]

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("En Olumlu Skor", f"{float(most_positive['score']):.2f}")
    col_b.metric("En Olumsuz Skor", f"{float(most_negative['score']):.2f}")
    col_c.metric("Son Analiz", label_to_tr(str(latest["label"])))

    st.dataframe(
        frame[
            [
                "created_at",
                "source_name",
                "user_message",
                "sentiment",
                "score",
                "confidence",
            ]
        ].sort_values("created_at", ascending=False),
        width="stretch",
        hide_index=True,
        column_config={
            "created_at": "Zaman",
            "source_name": "Kaynak",
            "user_message": "Mesaj",
            "sentiment": "Duygu",
            "score": st.column_config.NumberColumn("Skor", format="%.2f"),
            "confidence": st.column_config.NumberColumn("Güven", format="%.2f"),
        },
    )


def render_batch_analysis() -> None:
    st.subheader("Toplu CSV Analizi")
    st.markdown(
        "<div class='section-kicker'>Yorum veya müşteri geri bildirimlerini CSV olarak yükleyip toplu analiz edin.</div>",
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader("CSV Dosyası Yükle", type=["csv"])
    if not uploaded_file:
        st.info("Örnek dosya: sample_data/reviews.csv")
        return

    try:
        data = pd.read_csv(io.BytesIO(uploaded_file.getvalue()))
    except Exception as exc:
        st.error(f"CSV okunamadı: {exc}")
        return

    if data.empty:
        st.warning("CSV dosyası boş görünüyor.")
        return

    col1, col2 = st.columns([1, 1])
    text_column = col1.selectbox("Metin Kolonu", options=list(data.columns))
    limit = col2.slider("Maksimum Satır", 1, min(len(data), 500), min(len(data), 100))

    if st.button("Toplu Analizi Başlat", type="primary"):
        texts = data[text_column].fillna("").astype(str).head(limit).tolist()
        model_type = st.session_state.get("model_type", "hybrid")
        results = analyze_many(texts, model_type=model_type)
        replies = [build_reply(result) for result in results]
        output = data.head(limit).copy()
        output["sentiment"] = [result.label_tr for result in results]
        output["score"] = [result.score for result in results]
        output["confidence"] = [result.confidence for result in results]

        st.session_state.batch_rows = list(zip(texts, replies, results))
        st.session_state.batch_output = output

    output = st.session_state.get("batch_output")
    if output is None:
        st.dataframe(data.head(20), width="stretch", hide_index=True)
        return

    st.dataframe(output, width="stretch", hide_index=True)
    csv_bytes = output.to_csv(index=False).encode("utf-8")

    col_a, col_b = st.columns([1, 1])
    col_a.download_button(
        "Sonuçları CSV Olarak İndir",
        data=csv_bytes,
        file_name=f"sentiment_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        width="stretch",
    )

    if col_b.button("Sonuçları Veritabanına Kaydet", width="stretch"):
        saved_count = save_batch(st.session_state.batch_rows)
        st.success(f"{saved_count} kayıt veritabanına eklendi.")


def render_model_training() -> None:
    st.subheader("Model Eğitimi & NLP Metrikleri")
    st.markdown(
        "<div class='section-kicker'>Makine öğrenmesi modelini Türkçe veri seti ile eğitebilir ve NLP performans metriklerini inceleyebilirsiniz.</div>",
        unsafe_allow_html=True,
    )

    dataset_path = "data/turkish_sentiment_dataset.csv"
    results_path = "data/training_results.json"

    # Load dataset info
    if Path(dataset_path).exists():
        df = pd.read_csv(dataset_path)
        col1, col2 = st.columns([1, 1.2], gap="large")
        
        with col1:
            st.markdown("### Eğitim Veri Seti")
            st.write(f"**Toplam Örnek Sayısı:** {len(df)}")
            
            # Label distribution
            counts = df["label"].value_counts().reset_index()
            counts.columns = ["Duygu", "Sayı"]
            counts["Duygu"] = counts["Duygu"].map({"positive": "Pozitif", "negative": "Negatif", "neutral": "Nötr"})
            
            chart = alt.Chart(counts).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("Duygu:N", sort=None, title="Duygu Sınıfı"),
                y=alt.Y("Sayı:Q", title="Örnek Sayısı"),
                color=alt.Color("Duygu:N", legend=None, scale=alt.Scale(range=["#ef4444", "#3b82f6", "#10b981"]))
            ).properties(height=200, width="container")
            
            st.altair_chart(chart, use_container_width=True)
            
        with col2:
            st.markdown("### Modeli Yönet")
            st.write("Model olarak metin vektörleştirmede **TF-IDF Vektörleştirici (n-gram: 1-2)** ve sınıflandırmada dengeli sınıf ağırlıklı **Lojistik Regresyon (Logistic Regression)** modeli kullanılmaktadır.")
            
            if st.button("Modeli Eğit (TF-IDF + Logistic Regression)", type="primary", width="stretch"):
                with st.spinner("Model eğitiliyor ve test ediliyor..."):
                    results = train_sentiment_model()
                    reload_ml_model()
                    st.success("Model başarıyla eğitildi ve sisteme entegre edildi!")
                    st.rerun()

            st.markdown("<br>", unsafe_allow_html=True)
            
            # Load and display training results
            if Path(results_path).exists():
                try:
                    with open(results_path, "r", encoding="utf-8") as f:
                        res = json.load(f)
                    
                    st.markdown("#### En Son Eğitim Sonuçları")
                    
                    # Metric cards in columns
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Doğruluk (Accuracy)", f"{res['accuracy'] * 100:.1f}%")
                    m2.metric("Veri Boyutu", f"{res['dataset_size']} Satır")
                    m3.metric("Eğitim Süresi", f"{res['elapsed_time_seconds'] * 1000:.1f} ms")
                    
                    # Classification report table
                    report = res["classification_report"]
                    metrics_data = []
                    for label in ["positive", "neutral", "negative"]:
                        if label in report:
                            metrics_data.append({
                                "Sınıf": "Pozitif" if label == "positive" else ("Nötr" if label == "neutral" else "Negatif"),
                                "Hassasiyet (Precision)": f"{report[label]['precision'] * 100:.1f}%",
                                "Duyarlılık (Recall)": f"{report[label]['recall'] * 100:.1f}%",
                                "F1-Skoru": f"{report[label]['f1-score'] * 100:.1f}%",
                                "Destek (Support)": int(report[label]['support'])
                            })
                    
                    metrics_df = pd.DataFrame(metrics_data)
                    st.markdown("##### Detaylı Performans Raporu (Sınıf Bazlı)")
                    st.dataframe(metrics_df, hide_index=True, width="stretch")
                    
                except Exception as e:
                    st.error(f"Eğitim sonuçları okunamadı: {e}")
            else:
                st.info("Model henüz eğitilmedi. Modeli başlatmak için yukarıdaki butona tıklayın.")
    else:
        st.error("Eğitim veri seti bulunamadı. Lütfen 'data/turkish_sentiment_dataset.csv' dosyasını oluşturun.")


def render_footer_note(rows: Iterable[dict[str, object]]) -> None:
    count = len(list(rows))
    st.caption(f"Yerel SQLite kayıt sayısı: {count}. Veriler data/sentiment_chatbot.sqlite3 dosyasında tutulur.")


def main() -> None:
    init_db()
    inject_styles()
    render_sidebar()

    rows = fetch_messages(limit=None)
    render_header(rows)

    tab_chat, tab_dashboard, tab_batch, tab_train = st.tabs(
        ["Sohbet ve Analiz", "Kontrol Paneli", "Toplu Analiz", "Model Eğitimi & Metrikler"]
    )

    with tab_chat:
        render_chat_and_analysis()
    with tab_dashboard:
        render_dashboard()
    with tab_batch:
        render_batch_analysis()
    with tab_train:
        render_model_training()

    render_footer_note(rows)


if __name__ == "__main__":
    main()
