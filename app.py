"""
Interactive ANN Visualizer - Main Application (Cyberpunk Redesign)

Run with: streamlit run app.py
"""

import streamlit as st
import numpy as np
import torch
from datasets import get_predefined_dataset, create_custom_dataset
from model import FlexibleANN
from trainer import ANNTrainer
from visualizer import plot_snapshot_grid, plot_loss_curves, plot_dataset_preview
from chatbot import ANNAssistant, analyze_loss_trend

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="NeuralViz // ANN Explorer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Global CSS — Cyberpunk Theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@300;400;500;600;700&family=Orbitron:wght@400;700;900&display=swap');

/* ── Root variables ── */
:root {
    --bg:        #050a0f;
    --bg2:       #080f18;
    --surface:   #0d1b2a;
    --border:    #0ff3;
    --neon-c:    #00f5ff;
    --neon-m:    #ff00c8;
    --neon-g:    #39ff14;
    --neon-y:    #ffe600;
    --text:      #c9e8f0;
    --text-dim:  #4a7a8a;
    --font-mono: 'Share Tech Mono', monospace;
    --font-ui:   'Rajdhani', sans-serif;
    --font-head: 'Orbitron', sans-serif;
}

/* ── Base reset ── */
html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--font-ui) !important;
}

[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed;
    inset: 0;
    background:
        repeating-linear-gradient(0deg, transparent, transparent 59px, #00f5ff08 60px),
        repeating-linear-gradient(90deg, transparent, transparent 59px, #00f5ff05 60px);
    pointer-events: none;
    z-index: 0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--bg2) !important;
    border-right: 1px solid var(--neon-c) !important;
    box-shadow: 4px 0 30px #00f5ff18 !important;
}
[data-testid="stSidebar"] * { font-family: var(--font-ui) !important; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4 {
    font-family: var(--font-head) !important;
    color: var(--neon-c) !important;
    letter-spacing: 0.08em;
    text-shadow: 0 0 12px var(--neon-c);
}

/* ── Sidebar divider ── */
[data-testid="stSidebar"] hr {
    border-color: var(--neon-c) !important;
    opacity: 0.2 !important;
}

/* ── Inputs ── */
input, textarea, select,
[data-testid="stTextInput"] input,
[data-testid="stSelectbox"] div,
[data-testid="stNumberInput"] input {
    background: #0a1929 !important;
    color: var(--neon-c) !important;
    border: 1px solid #00f5ff44 !important;
    border-radius: 2px !important;
    font-family: var(--font-mono) !important;
    font-size: 0.85rem !important;
}
input:focus, textarea:focus {
    border-color: var(--neon-c) !important;
    box-shadow: 0 0 10px #00f5ff55 !important;
}

/* ── Sliders ── */
[data-testid="stSlider"] [role="slider"] {
    background: var(--neon-c) !important;
    box-shadow: 0 0 8px var(--neon-c) !important;
}
[data-testid="stSlider"] div[data-testid="stSliderTrack"] > div {
    background: var(--neon-c) !important;
}

/* ── Buttons ── */
.stButton > button {
    font-family: var(--font-head) !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.15em !important;
    font-weight: 700 !important;
    background: transparent !important;
    color: var(--neon-c) !important;
    border: 1px solid var(--neon-c) !important;
    border-radius: 2px !important;
    padding: 0.55rem 1.4rem !important;
    transition: all 0.2s ease !important;
    text-transform: uppercase !important;
}
.stButton > button:hover {
    background: var(--neon-c) !important;
    color: var(--bg) !important;
    box-shadow: 0 0 20px var(--neon-c), 0 0 40px #00f5ff44 !important;
}

/* Primary button — magenta accent */
.stButton > button[kind="primary"] {
    color: var(--neon-m) !important;
    border-color: var(--neon-m) !important;
}
.stButton > button[kind="primary"]:hover {
    background: var(--neon-m) !important;
    color: var(--bg) !important;
    box-shadow: 0 0 20px var(--neon-m), 0 0 40px #ff00c844 !important;
}

/* ── Radio buttons ── */
[data-testid="stRadio"] label {
    color: var(--text) !important;
    font-family: var(--font-ui) !important;
}
[data-testid="stRadio"] [data-testid="stMarkdownContainer"] p { color: var(--neon-c) !important; }

/* ── Checkboxes ── */
[data-testid="stCheckbox"] label { color: var(--text) !important; }

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: var(--surface) !important;
    border: 1px solid #00f5ff22 !important;
    border-radius: 2px !important;
    padding: 0.8rem 1rem !important;
}
[data-testid="stMetricLabel"] { color: var(--text-dim) !important; font-family: var(--font-mono) !important; font-size: 0.7rem !important; }
[data-testid="stMetricValue"] { color: var(--neon-c) !important; font-family: var(--font-head) !important; text-shadow: 0 0 10px var(--neon-c); }

/* ── Expander ── */
[data-testid="stExpander"] {
    background: var(--surface) !important;
    border: 1px solid #00f5ff33 !important;
    border-radius: 2px !important;
}
[data-testid="stExpander"] summary {
    font-family: var(--font-head) !important;
    color: var(--neon-c) !important;
    letter-spacing: 0.08em;
}

/* ── Spinner ── */
[data-testid="stSpinner"] { color: var(--neon-c) !important; }

/* ── Info / Success / Error boxes ── */
[data-testid="stAlert"] {
    background: #0d1b2a !important;
    border-radius: 2px !important;
    font-family: var(--font-mono) !important;
}

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    background: #0a1929 !important;
    border: 1px solid #00f5ff22 !important;
    border-radius: 2px !important;
    font-family: var(--font-ui) !important;
}

/* ── Chat input ── */
[data-testid="stChatInput"] textarea {
    background: #0a1929 !important;
    color: var(--neon-c) !important;
    border: 1px solid var(--neon-c) !important;
    font-family: var(--font-mono) !important;
}

/* ── Headings in main area ── */
h1 { font-family: var(--font-head) !important; color: var(--neon-c) !important; text-shadow: 0 0 20px var(--neon-c), 0 0 60px #00f5ff44; letter-spacing: 0.1em; }
h2 { font-family: var(--font-head) !important; color: var(--neon-c) !important; letter-spacing: 0.08em; }
h3 { font-family: var(--font-head) !important; color: var(--neon-m) !important; letter-spacing: 0.06em; text-shadow: 0 0 8px var(--neon-m); }
h4 { font-family: var(--font-ui) !important; color: var(--text) !important; font-weight: 600; letter-spacing: 0.04em; }
p, li { font-family: var(--font-ui) !important; color: var(--text) !important; line-height: 1.7; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--neon-c); border-radius: 0; }

/* ── Caption / small text ── */
small, .stCaption, [data-testid="stCaptionContainer"] { color: var(--text-dim) !important; font-family: var(--font-mono) !important; font-size: 0.72rem !important; }

/* ── Section card wrapper ── */
.cx-card {
    background: var(--surface);
    border: 1px solid #00f5ff22;
    border-left: 3px solid var(--neon-c);
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    position: relative;
}
.cx-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, var(--neon-c), transparent);
}

/* ── Chat panel ── */
.cx-chat-panel {
    background: #06111c;
    border: 1px solid #00f5ff33;
    border-radius: 2px;
    padding: 0;
    max-height: 420px;
    overflow-y: auto;
}

/* ── Neon badge ── */
.cx-badge {
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 0.7rem;
    color: var(--neon-g);
    border: 1px solid var(--neon-g);
    padding: 0.15rem 0.5rem;
    letter-spacing: 0.1em;
    margin-right: 0.4rem;
    text-shadow: 0 0 6px var(--neon-g);
}
.cx-badge.magenta { color: var(--neon-m) !important; border-color: var(--neon-m) !important; text-shadow: 0 0 6px var(--neon-m) !important; }
.cx-badge.cyan    { color: var(--neon-c) !important; border-color: var(--neon-c) !important; text-shadow: 0 0 6px var(--neon-c) !important; }

/* ── Horizontal rule ── */
hr { border-color: #00f5ff18 !important; }

/* ── Number input arrows ── */
[data-testid="stNumberInput"] button {
    background: transparent !important;
    color: var(--neon-c) !important;
    border: none !important;
}

/* ── Selectbox dropdown ── */
[data-testid="stSelectbox"] > div > div {
    background: #0a1929 !important;
    border: 1px solid #00f5ff44 !important;
    color: var(--neon-c) !important;
    border-radius: 2px !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Session State
# ─────────────────────────────────────────────
def initialize_session_state():
    defaults = {
        "trained": False,
        "training_results": None,
        "chatbot": None,
        "dataset_preview": None,
        "current_dataset": None,
        "current_model_config": None,
        "chat_history": [],
        "show_chat": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ─────────────────────────────────────────────
# Onboarding
# ─────────────────────────────────────────────
def render_onboarding():
    st.markdown("""
    <div style="text-align:center; padding: 2rem 0 1rem;">
        <div style="font-family:'Share Tech Mono',monospace; color:#00f5ff55; font-size:0.75rem; letter-spacing:0.3em; margin-bottom:0.5rem;">
            SYSTEM ONLINE // v2.0.0
        </div>
        <h1 style="font-size:2.8rem; margin:0;">NEURAL<span style="color:#ff00c8;">VIZ</span></h1>
        <div style="font-family:'Rajdhani',sans-serif; color:#4a7a8a; font-size:1.1rem; letter-spacing:0.2em; margin-top:0.3rem;">
            ARTIFICIAL NEURAL NETWORK EXPLORER
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:1px; background:linear-gradient(90deg,transparent,#00f5ff,transparent); margin:1rem 0 2rem;'></div>", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    cards = [
        ("⬡", "#00f5ff", "DECISION BOUNDARIES", "See how the model carves 2D space into class regions"),
        ("◈", "#ff00c8", "EPOCH SNAPSHOTS", "Watch the boundary evolve from noise to clarity"),
        ("◇", "#39ff14", "LOSS CURVES", "Track training vs. test loss over time"),
        ("⚛", "#ffe600", "AI ASSISTANT", "Ask an AI to diagnose your training behavior"),
    ]
    for col, (icon, color, title, desc) in zip([col1, col2, col3, col4], cards):
        with col:
            st.markdown(f"""
            <div class="cx-card" style="border-left-color:{color}; text-align:center; min-height:160px;">
                <div style="font-size:2rem; color:{color}; text-shadow:0 0 14px {color};">{icon}</div>
                <div style="font-family:'Orbitron',sans-serif; font-size:0.7rem; color:{color};
                            letter-spacing:0.15em; margin:0.6rem 0 0.4rem;">{title}</div>
                <div style="font-family:'Rajdhani',sans-serif; color:#4a7a8a; font-size:0.88rem; line-height:1.5;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height:1px; background:linear-gradient(90deg,transparent,#ff00c8,transparent); margin:2rem 0;'></div>", unsafe_allow_html=True)

    st.markdown("""
    <div style="text-align:center; font-family:'Share Tech Mono',monospace; color:#4a7a8a; font-size:0.8rem; letter-spacing:0.15em;">
        ► CONFIGURE SIDEBAR &nbsp;→&nbsp; PREVIEW DATASET &nbsp;→&nbsp; TRAIN MODEL &nbsp;→&nbsp; ANALYZE RESULTS
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
def render_sidebar():
    st.sidebar.markdown("""
    <div style="padding: 0.5rem 0 1rem;">
        <div style="font-family:'Orbitron',sans-serif; font-size:1rem; color:#00f5ff;
                    text-shadow:0 0 10px #00f5ff; letter-spacing:0.15em;">⚙ CONTROL PANEL</div>
    </div>
    """, unsafe_allow_html=True)
    st.sidebar.divider()

    # API Key
    st.sidebar.markdown("#### 🔑 API KEY")
    api_key = st.sidebar.text_input(
        "Google Gemini API Key", type="password",
        placeholder="Paste your key here…",
        help="Get yours at https://aistudio.google.com/")
    st.sidebar.caption("Required for AI Assistant")

    if api_key and st.session_state.chatbot is None:
        try:
            st.session_state.chatbot = ANNAssistant(api_key)
            st.sidebar.success("✔ AI ASSISTANT ONLINE")
        except Exception as e:
            st.sidebar.error(f"✘ INIT FAILED: {e}")

    st.sidebar.markdown("---")

    # Dataset
    st.sidebar.markdown("#### 🧪 DATASET")
    dataset_mode = st.sidebar.radio(
        "Mode", ["Predefined Datasets", "Custom Dataset"],
        help="Predefined: benchmarks. Custom: tune your own.")

    config = {"dataset_mode": dataset_mode}
    if dataset_mode == "Predefined Datasets":
        config.update(render_predefined_dataset_config())
    else:
        config.update(render_custom_dataset_config())

    st.sidebar.markdown("---")

    # Architecture
    st.sidebar.markdown("#### 🏗 ARCHITECTURE")
    config["hidden_layers"] = st.sidebar.slider(
        "Hidden Layers", min_value=0, max_value=20, value=2,
        help="0 = linear model")
    config["neurons_per_layer"] = st.sidebar.slider(
        "Neurons / Layer", min_value=6, max_value=152, value=16, step=4)

    st.sidebar.markdown("---")

    # Training
    st.sidebar.markdown("#### 🎯 TRAINING")
    config["epochs"] = st.sidebar.number_input(
        "Epochs", min_value=10, max_value=10000, value=100, step=10)

    lrs = [0.00001, 0.0001, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]
    config["learning_rate"] = st.sidebar.selectbox("Learning Rate", lrs, index=5)

    config["activation"] = st.sidebar.selectbox(
        "Activation Function", ["ReLu", "Sigmoid", "Tanh", "Linear"])

    config["regularization"] = st.sidebar.selectbox(
        "Regularization", ["None", "L1", "L2"])

    if config["regularization"] != "None":
        config["reg_strength"] = st.sidebar.number_input(
            "Reg. Strength", min_value=0.0001, max_value=1.0,
            value=0.01, step=0.001, format="%.4f")
    else:
        config["reg_strength"] = 0.0

    config["problem_type"] = st.sidebar.selectbox(
        "Problem Type", ["Classification", "Regression"])

    return config


def render_predefined_dataset_config():
    dataset_name = st.sidebar.selectbox(
        "Dataset", ["Moons", "Circles", "Classification", "XOR"])
    n_samples = st.sidebar.slider("Samples", 50, 5000, 200, 50)
    noise = st.sidebar.slider("Noise", 0.0, 0.5, 0.1, 0.05)
    return {"dataset_type": "predefined", "dataset_name": dataset_name,
            "n_samples": n_samples, "noise": noise}


def render_custom_dataset_config():
    n_samples = st.sidebar.slider("Samples", 50, 5000, 200, 50)
    n_classes = st.sidebar.slider("Classes", 2, 5, 2)
    noise = st.sidebar.slider("Noise", 0.0, 1.0, 0.3, 0.1)
    use_imbalance = st.sidebar.checkbox("Class Imbalance")
    class_weights = None
    if use_imbalance:
        st.sidebar.markdown("**Class Weights**")
        class_weights = [
            st.sidebar.slider(f"Class {i} Weight", 0.1, 5.0, 1.0, 0.1)
            for i in range(n_classes)
        ]
    return {"dataset_type": "custom", "n_samples": n_samples,
            "n_classes": n_classes, "noise": noise, "class_weights": class_weights}


# ─────────────────────────────────────────────
# Data & Training helpers
# ─────────────────────────────────────────────
def generate_dataset(config):
    if config["dataset_type"] == "predefined":
        return get_predefined_dataset(
            config["dataset_name"], n_samples=config["n_samples"], noise=config["noise"])
    return create_custom_dataset(
        n_samples=config["n_samples"], n_classes=config["n_classes"],
        noise=config["noise"], class_weights=config["class_weights"])


def train_model(config, X, y):
    input_size = X.shape[1]
    output_size = len(np.unique(y)) if config["problem_type"].lower() == "classification" else 1

    model = FlexibleANN(
        input_size=input_size,
        hidden_layers=config["hidden_layers"],
        neurons_per_layer=config["neurons_per_layer"],
        output_size=output_size,
        activation=config["activation"])

    model_config = {
        "input_size": input_size,
        "hidden_layers": config["hidden_layers"],
        "neurons_per_layer": config["neurons_per_layer"],
        "output_size": output_size,
        "activation": config["activation"],
        "total_params": model.count_parameters()}

    trainer = ANNTrainer(model, problem_type=config["problem_type"].lower())
    reg_type = None if config["regularization"] == "None" else config["regularization"].lower()

    results = trainer.train(
        X, y, epochs=config["epochs"],
        learning_rate=config["learning_rate"],
        reg_type=reg_type, reg_strength=config["reg_strength"])

    results.update({"model": model, "model_config": model_config,
                    "X": X, "y": y, "config": config})
    return results


# ─────────────────────────────────────────────
# Results
# ─────────────────────────────────────────────
def render_training_results(results):
    # Header
    st.markdown("""
    <div style="display:flex; align-items:center; gap:1rem; margin-bottom:1.5rem;">
        <div style="font-family:'Orbitron',sans-serif; font-size:1.3rem; color:#00f5ff;
                    text-shadow:0 0 15px #00f5ff; letter-spacing:0.12em;">TRAINING COMPLETE</div>
        <div style="height:1px; flex:1; background:linear-gradient(90deg,#00f5ff44,transparent);"></div>
        <div style="font-family:'Share Tech Mono',monospace; color:#39ff14; font-size:0.75rem;">■ RESULTS LOADED</div>
    </div>
    """, unsafe_allow_html=True)

    # Metrics row
    mc1, mc2, mc3, mc4 = st.columns(4)
    metrics = [
        ("TRAIN LOSS", f"{results['train_losses'][-1]:.4f}", "#00f5ff"),
        ("TEST LOSS",  f"{results['test_losses'][-1]:.4f}",  "#ff00c8"),
        ("BEST LOSS",  f"{min(results['test_losses']):.4f}",  "#39ff14"),
        ("PARAMETERS", f"{results['model_config']['total_params']:,}", "#ffe600"),
    ]
    for col, (label, value, color) in zip([mc1, mc2, mc3, mc4], metrics):
        with col:
            st.markdown(f"""
            <div style="background:#0d1b2a; border:1px solid {color}33;
                        border-left:3px solid {color}; padding:1rem; text-align:center;">
                <div style="font-family:'Share Tech Mono',monospace; font-size:0.65rem;
                            color:#4a7a8a; letter-spacing:0.15em;">{label}</div>
                <div style="font-family:'Orbitron',monospace; font-size:1.4rem;
                            color:{color}; text-shadow:0 0 10px {color}; margin-top:0.3rem;">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height:1.5rem;'></div>", unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2])

    with col1:
        st.markdown("""
        <div style="font-family:'Orbitron',sans-serif; font-size:0.85rem; color:#00f5ff;
                    letter-spacing:0.12em; margin-bottom:0.5rem;">◈ DECISION BOUNDARY EVOLUTION</div>
        """, unsafe_allow_html=True)
        fig_snap = plot_snapshot_grid(
            snapshots=results["snapshots"],
            snapshot_epochs=results["snapshot_epochs"],
            model_class=FlexibleANN,
            model_config={k: results["model_config"][k]
                          for k in ["input_size", "hidden_layers", "neurons_per_layer",
                                    "output_size", "activation"]},
            X=results["X"], y=results["y"])
        st.pyplot(fig_snap)

    with col2:
        st.markdown("""
        <div style="font-family:'Orbitron',sans-serif; font-size:0.85rem; color:#ff00c8;
                    letter-spacing:0.12em; margin-bottom:0.5rem;">◇ LOSS CURVES</div>
        """, unsafe_allow_html=True)
        fig_loss = plot_loss_curves(results["train_losses"], results["test_losses"])
        st.pyplot(fig_loss)


# ─────────────────────────────────────────────
# Chatbot — redesigned
# ─────────────────────────────────────────────
def render_chatbot_interface(results):
    st.markdown("<div style='height:1px; background:linear-gradient(90deg,transparent,#ff00c8,transparent); margin:2rem 0;'></div>", unsafe_allow_html=True)

    # Header
    st.markdown("""
    <div style="display:flex; align-items:center; gap:1rem; margin-bottom:1.2rem;">
        <div style="font-family:'Orbitron',sans-serif; font-size:1.1rem; color:#ffe600;
                    text-shadow:0 0 12px #ffe600; letter-spacing:0.12em;">⚛ AI ASSISTANT</div>
        <div style="height:1px; flex:1; background:linear-gradient(90deg,#ffe60044,transparent);"></div>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.chatbot is None:
        st.markdown("""
        <div style="background:#0d1b2a; border:1px solid #ffe60033; border-left:3px solid #ffe600;
                    padding:1rem 1.4rem; font-family:'Share Tech Mono',monospace; font-size:0.82rem;
                    color:#ffe600; letter-spacing:0.05em;">
            ⚠ AI ASSISTANT OFFLINE — Add your Gemini API key in the sidebar to activate.
        </div>
        """, unsafe_allow_html=True)
        return

    # Build context
    dataset_info = {
        "type": results["config"].get("dataset_name", "Custom"),
        "n_samples": len(results["X"]),
        "n_classes": len(np.unique(results["y"])),
        "n_features": results["X"].shape[1],
        "details": f"Noise: {results['config'].get('noise', 'N/A')}",
    }
    training_results_info = {
        "epochs": results["config"]["epochs"],
        "learning_rate": results["config"]["learning_rate"],
        "regularization": results["config"]["regularization"],
        "problem_type": results["config"]["problem_type"],
        "initial_train_loss": results["train_losses"][0],
        "final_train_loss": results["train_losses"][-1],
        "initial_test_loss": results["test_losses"][0],
        "final_test_loss": results["test_losses"][-1],
        "best_test_loss": min(results["test_losses"]),
        "loss_trend": analyze_loss_trend(results["test_losses"]),
    }
    context_info = {
        "dataset_info": dataset_info,
        "model_config": results["model_config"],
        "training_results": training_results_info,
    }

    # Two-column layout: quick actions left, chat right
    left, right = st.columns([1, 2])

    with left:
        st.markdown("""
        <div style="font-family:'Share Tech Mono',monospace; font-size:0.7rem;
                    color:#4a7a8a; letter-spacing:0.12em; margin-bottom:0.8rem;">QUICK ACTIONS</div>
        """, unsafe_allow_html=True)

        suggestions = [
            ("📊 Auto-Analyze", None),          # triggers API
            ("❓ Why did loss plateau?", "Why did my loss plateau?"),
            ("🔧 Suggest improvements", "What improvements would you suggest for my model?"),
            ("📖 Explain overfitting", "Explain overfitting and how to detect it in my results."),
            ("⚡ Tune learning rate", "How should I adjust the learning rate for better results?"),
        ]

        for label, question in suggestions:
            if st.button(label, use_container_width=True, key=f"quick_{label}"):
                if question is None:
                    # Auto-analyze
                    with st.spinner("Analyzing…"):
                        analysis = st.session_state.chatbot.analyze_training(
                            results["train_losses"], results["test_losses"])
                        st.session_state.chat_history.append(("📊 Auto-Analyze Training", analysis))
                        st.rerun()
                else:
                    with st.spinner("Thinking…"):
                        response = st.session_state.chatbot.ask(question, context_info)
                        st.session_state.chat_history.append((question, response))
                        st.rerun()

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

        # Model info panel
        mc = results["model_config"]
        st.markdown(f"""
        <div style="background:#06111c; border:1px solid #00f5ff22; padding:0.9rem;
                    font-family:'Share Tech Mono',monospace; font-size:0.72rem; line-height:1.9;">
            <div style="color:#4a7a8a; letter-spacing:0.1em; margin-bottom:0.4rem;">MODEL INFO</div>
            <div><span style="color:#00f5ff88;">LAYERS  </span><span style="color:#c9e8f0;">{mc['hidden_layers']}</span></div>
            <div><span style="color:#00f5ff88;">NEURONS </span><span style="color:#c9e8f0;">{mc['neurons_per_layer']}</span></div>
            <div><span style="color:#00f5ff88;">ACTIV.  </span><span style="color:#c9e8f0;">{mc['activation']}</span></div>
            <div><span style="color:#00f5ff88;">PARAMS  </span><span style="color:#c9e8f0;">{mc['total_params']:,}</span></div>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown("""
        <div style="font-family:'Share Tech Mono',monospace; font-size:0.7rem;
                    color:#4a7a8a; letter-spacing:0.12em; margin-bottom:0.8rem;">CONVERSATION LOG</div>
        """, unsafe_allow_html=True)

        # Chat history container
        chat_container = st.container(height=320)
        with chat_container:
            if not st.session_state.chat_history:
                st.markdown("""
                <div style="text-align:center; padding:2rem; font-family:'Share Tech Mono',monospace;
                            color:#1a3a4a; font-size:0.8rem; letter-spacing:0.1em;">
                    ── NO TRANSMISSIONS YET ──<br>
                    <span style="font-size:0.7rem;">Use quick actions or type below</span>
                </div>
                """, unsafe_allow_html=True)
            else:
                for question, answer in st.session_state.chat_history:
                    with st.chat_message("user"):
                        st.markdown(f"<span style='font-family:Rajdhani,sans-serif; color:#c9e8f0;'>{question}</span>", unsafe_allow_html=True)
                    with st.chat_message("assistant"):
                        st.markdown(f"<span style='font-family:Rajdhani,sans-serif; color:#c9e8f0;'>{answer}</span>", unsafe_allow_html=True)

        # Input row
        inp_col, btn_col = st.columns([5, 1])
        with inp_col:
            user_q = st.chat_input(
                placeholder="Ask anything about your network…",
                key="chatbot_input")
        with btn_col:
            st.markdown("<div style='height:0.3rem;'></div>", unsafe_allow_html=True)
            if st.button("🗑", help="Clear history", key="clear_chat"):
                st.session_state.chat_history = []
                st.rerun()

        if user_q:
            with st.spinner("Thinking…"):
                response = st.session_state.chatbot.ask(user_q, context_info)
                st.session_state.chat_history.append((user_q, response))
                st.rerun()


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main():
    initialize_session_state()
    config = render_sidebar()

    if not st.session_state.trained:
        render_onboarding()

        st.markdown("<div style='height:1px; background:linear-gradient(90deg,transparent,#00f5ff,transparent); margin:2rem 0;'></div>", unsafe_allow_html=True)

        c1, c2, c3 = st.columns([1, 1, 1])
        with c2:
            if st.button("⬡  Preview Dataset", use_container_width=True):
                with st.spinner("Generating dataset…"):
                    X, y = generate_dataset(config)
                    st.session_state.current_dataset = (X, y)
                    fig = plot_dataset_preview(
                        X, y,
                        title=f"Dataset: {config.get('dataset_name', 'Custom')}")
                    st.pyplot(fig)

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns([1, 1, 1])
        with c2:
            if st.button("⚡  TRAIN MODEL", use_container_width=True, type="primary"):
                with st.spinner("Training… please wait."):
                    X, y = generate_dataset(config)
                    results = train_model(config, X, y)
                    st.session_state.training_results = results
                    st.session_state.trained = True
                    st.rerun()

    else:
        render_training_results(st.session_state.training_results)
        render_chatbot_interface(st.session_state.training_results)

        st.markdown("<div style='height:1px; background:linear-gradient(90deg,transparent,#00f5ff,transparent); margin:2rem 0;'></div>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns([1, 1, 1])
        with c2:
            if st.button("↺  TRAIN NEW MODEL", use_container_width=True):
                st.session_state.trained = False
                st.session_state.training_results = None
                st.rerun()


if __name__ == "__main__":
    main()