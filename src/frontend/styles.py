import streamlit as st


def apply_custom_css():
    st.markdown(
        """
        <style>
        :root { color-scheme: light; }

        :root {
            --ink: #17243a;
            --muted: #68758a;
            --line: #dde5ee;
            --surface: #ffffff;
            --canvas: #f4f7fb;
            --navy: #183b56;
            --teal: #1aa6a6;
            --blue: #3568d4;
        }

        html, body, .stApp {
            background: linear-gradient(135deg, #f7f9fc 0%, #eef4f8 100%) !important;
            color: #17243a !important;
        }

        [data-testid="stAppViewContainer"] {
            background: transparent !important;
        }

        [data-testid="stHeader"] {
            height: 0 !important;
            min-height: 0 !important;
            max-height: 0 !important;
            background: transparent !important;
            border: none !important;
            visibility: hidden !important;
        }

        [data-testid="stToolbar"] {
            display: none !important;
        }

        [data-testid="stSidebar"] {
            background: #ffffff !important;
            border-right: 1px solid #dde5ee;
            color: #17243a !important;
        }

        [data-testid="stSidebar"] * {
            color: #17243a;
        }

        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
            color: #68758a !important;
        }

        [data-testid="stAppViewContainer"] > .main {
            max-width: 1240px;
            margin: 0 auto;
        }

        .block-container {
            max-width: 1240px;
            padding: 1.25rem 2rem 3rem;
        }

        h1, h2, h3, h4, h5, h6, p, label,
        [data-testid="stMarkdownContainer"] * {
            font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }

        p, label, h1, h2, h3, h4, h5, h6,
        [data-testid="stMarkdownContainer"],
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label,
        [data-testid="stSelectbox"] label,
        [data-testid="stTextInput"] label,
        [data-testid="stTextArea"] label,
        [data-testid="stNumberInput"] label {
            color: #17243a !important;
            opacity: 1 !important;
        }

        [data-testid="stCaptionContainer"], .caption {
            color: #68758a !important;
        }

        [data-testid="stTextArea"] textarea,
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stSelectbox"] [data-baseweb="select"] > div {
            background: #ffffff !important;
            color: #17243a !important;
            -webkit-text-fill-color: #17243a !important;
            border: 1px solid #cdd8e5 !important;
            border-radius: 10px;
            caret-color: #183b56;
        }

        [data-testid="stTextArea"] textarea::placeholder,
        [data-testid="stTextInput"] input::placeholder {
            color: #8794a5 !important;
            -webkit-text-fill-color: #8794a5 !important;
            opacity: 1;
        }

        [data-testid="stTextArea"] textarea:focus,
        [data-testid="stTextInput"] input:focus,
        [data-testid="stNumberInput"] input:focus {
            border-color: #77aaa9 !important;
            box-shadow: 0 0 0 2px rgba(26, 166, 166, 0.12) !important;
        }

        [data-testid="stForm"] {
            background: #ffffff !important;
            border: 1px solid #dde5ee;
            border-radius: 16px;
            padding: 1.25rem;
            box-shadow: 0 10px 28px rgba(31, 54, 78, 0.06);
        }

        [data-testid="stExpander"] {
            border: 1px solid #dde5ee;
            border-radius: 10px;
            background: #fbfdff !important;
            margin-top: 0.55rem;
            color: #17243a !important;
        }

        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary * {
            color: #17243a !important;
        }

        [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
            background: #ffffff !important;
        }

        [data-testid="stSelectbox"] [data-baseweb="select"] *,
        [data-testid="stSelectbox"] [data-baseweb="select"] div,
        [data-testid="stSelectbox"] [data-baseweb="select"] span,
        [data-testid="stSelectbox"] [role="combobox"] {
            background-color: #ffffff !important;
            color: #17243a !important;
            -webkit-text-fill-color: #17243a !important;
        }

        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary *,
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary span,
        [data-testid="stExpander"] summary svg,
        [data-testid="stExpander"] [data-testid="stExpanderDetails"] *,
        [data-testid="stExpander"] [data-testid="stExpanderDetails"] p,
        [data-testid="stExpander"] [data-testid="stExpanderDetails"] label {
            color: #17243a !important;
            -webkit-text-fill-color: #17243a !important;
            fill: #17243a !important;
            opacity: 1 !important;
        }

        .stButton button,
        [data-testid="stFormSubmitButton"] button {
            min-height: 48px;
            border: 0;
            border-radius: 10px;
            background: linear-gradient(135deg, #1d5e7a 0%, #183b56 100%) !important;
            color: #ffffff !important;
            font-weight: 750;
            letter-spacing: 0.01em;
            box-shadow: 0 8px 18px rgba(24, 59, 86, 0.18);
        }

        .stButton button:hover,
        [data-testid="stFormSubmitButton"] button:hover {
            background: linear-gradient(135deg, #24718f 0%, #1d4b67 100%) !important;
            border: 0;
            color: #ffffff !important;
        }

        [data-testid="stAlert"] {
            background: #eef5f7 !important;
            color: #17243a !important;
            border-radius: 10px;
        }

        [data-testid="stAlert"] * {
            color: #17243a !important;
        }

        [data-testid="stMetric"] {
            background: #ffffff !important;
            border: 1px solid #dde5ee;
            border-radius: 12px;
            padding: 1rem;
        }

        hr {
            border: none;
            height: 1px;
            background: #dde5ee;
        }

        @media (max-width: 768px) {
            .block-container { padding: 0.75rem 1rem 2rem; }
        }

        [data-testid="stNumberInput"] > div,
        [data-testid="stNumberInput"] [data-baseweb="input"],
        [data-testid="stNumberInput"] [data-baseweb="input"] > div,
        [data-testid="stSelectbox"] > div,
        [data-testid="stSelectbox"] [data-baseweb="select"],
        [data-testid="stSelectbox"] [data-baseweb="select"] > div,
        [data-testid="stSelectbox"] [role="listbox"] {
            background: #ffffff !important;
            background-color: #ffffff !important;
            color: #17243a !important;
            -webkit-text-fill-color: #17243a !important;
            border-color: #cdd8e5 !important;
        }

        [data-testid="stNumberInput"] input,
        [data-testid="stNumberInput"] button,
        [data-testid="stNumberInput"] svg,
        [data-testid="stSelectbox"] input,
        [data-testid="stSelectbox"] button,
        [data-testid="stSelectbox"] svg,
        [data-testid="stSelectbox"] [role="option"] {
            background: transparent !important;
            color: #17243a !important;
            -webkit-text-fill-color: #17243a !important;
            fill: #17243a !important;
        }

        [data-baseweb="menu"],
        [data-baseweb="menu"] > div,
        [data-baseweb="menu"] ul,
        [role="listbox"] {
            background: #ffffff !important;
            background-color: #ffffff !important;
            color: #17243a !important;
            border: 1px solid #cdd8e5 !important;
            box-shadow: 0 12px 28px rgba(31, 54, 78, 0.16) !important;
        }

        [data-baseweb="menu"] *,
        [role="listbox"] *,
        [role="option"] {
            background-color: #ffffff !important;
            color: #17243a !important;
            -webkit-text-fill-color: #17243a !important;
            opacity: 1 !important;
        }

        [role="option"]:hover,
        [role="option"][aria-selected="true"] {
            background: #edf5f7 !important;
            background-color: #edf5f7 !important;
            color: #183b56 !important;
            -webkit-text-fill-color: #183b56 !important;
        }

        [data-testid="stRadio"] label,
        [data-testid="stRadio"] label p,
        [data-testid="stRadio"] label span,
        [data-testid="stRadio"] [role="radiogroup"] {
            color: #17243a !important;
            -webkit-text-fill-color: #17243a !important;
            opacity: 1 !important;
        }

        [data-testid="stRadio"] [role="radiogroup"] > label {
            background: #ffffff !important;
            border: 1px solid #d5dfeb;
            border-radius: 999px;
            padding: 0.42rem 0.62rem;
            margin-right: 0.35rem;
            color: #17243a !important;
        }

        [data-testid="stNumberInput"] {
            background: #ffffff !important;
            border-radius: 10px;
        }

        [data-testid="stNumberInput"] [data-testid="stWidgetLabel"] p,
        [data-testid="stNumberInput"] [data-testid="stWidgetLabel"] label {
            color: #17243a !important;
            -webkit-text-fill-color: #17243a !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )