""" Design tokens and configuration constants.

Visual language: clean light mode with deep navy accent.
Restrained, typographically precise. No gradients, no heavy shadows.
"""


class Colors:
    BACKGROUND = "#FFFFFF"
    SURFACE = "#F9FAFB"
    SURFACE_RAISED = "#FFFFFF"
    BORDER = "#E5E7EB"

    TEXT_PRIMARY_OPACITY = 0.92
    TEXT_SECONDARY_OPACITY = 0.65
    TEXT_TERTIARY_OPACITY = 0.45
    TEXT_FAINT_OPACITY = 0.25

    ACCENT = "#1F4E79"  # deep navy
    ACCENT_DIM = "rgba(31, 78, 121, 0.10)"

    DANGER = "#DC2626"
    DANGER_DIM = "rgba(220, 38, 38, 0.08)"

    WARNING = "#D97706"
    WARNING_DIM = "rgba(217, 119, 6, 0.08)"

    SUCCESS = "#16A34A"
    SUCCESS_DIM = "rgba(22, 163, 74, 0.08)"

    BORDER_REST_OPACITY = 0.06
    BORDER_HOVER_OPACITY = 0.12
    BORDER_ACTIVE_OPACITY = 0.18

    @staticmethod
    def text_primary():
        return f"rgba(0, 0, 0, {Colors.TEXT_PRIMARY_OPACITY})"

    @staticmethod
    def text_secondary():
        return f"rgba(0, 0, 0, {Colors.TEXT_SECONDARY_OPACITY})"

    @staticmethod
    def text_tertiary():
        return f"rgba(0, 0, 0, {Colors.TEXT_TERTIARY_OPACITY})"

    @staticmethod
    def text_faint():
        return f"rgba(0, 0, 0, {Colors.TEXT_FAINT_OPACITY})"

    @staticmethod
    def border_rest():
        return f"rgba(0, 0, 0, {Colors.BORDER_REST_OPACITY})"

    @staticmethod
    def border_hover():
        return f"rgba(0, 0, 0, {Colors.BORDER_HOVER_OPACITY})"

    @staticmethod
    def border_active():
        return f"rgba(0, 0, 0, {Colors.BORDER_ACTIVE_OPACITY})"

class Typography:
    HEADING_FAMILY = "'Inter', sans-serif"
    BODY_FAMILY = "'Inter', sans-serif"
    MONO_FAMILY = "'JetBrains Mono', monospace"
    HEADING_WEIGHT = 600
    BODY_WEIGHT = 400
    GOOGLE_FONTS_URL = "https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400&display=swap"
    
class Spacing:
    BASE = 8
    CARD_PADDING = 28
    CARD_GAP = 20
    SECTION_GAP = 40

CONTROLLED_VOCABULARY = [
    "ZERO_SHOT_CONFUSION",
    "FINE_GRAINED_CONFUSION",
    "SCALE_MISMATCH",
    "LOW_TEXTURE_REGION",
    "LIGHTING_EXTREME",
    "OOD_FAILURE",
    "BOUNDARY_FAILURE",
]

ANNOTATION_STATES = [
    "pending",
    "auto_accepted",
    "human_review",
    "edge_case",
    "reviewed",
    "discarded",
    "auto_failure_tagged",
    "novel_failure",
    "failure_confirmed",
]

REVIEW_ACTIONS = ["approved", "modified", "discarded"]

AGENT_DECISION_STYLES = {
    "auto_accept": (Colors.SUCCESS, Colors.SUCCESS_DIM, "Auto Accept"),
    "send_to_review": (Colors.WARNING, Colors.WARNING_DIM, "Send to Review"),
    "discard": (Colors.DANGER, Colors.DANGER_DIM, "Discard"),
    "auto_failure_tag": (Colors.DANGER, Colors.DANGER_DIM, "Auto Failure Tag"),
    "novel_failure_review": ("#7C3AED", "rgba(124,58,237,0.08)", "Novel Failure"),
}

ANNOTATION_STATE_STYLES = {
    "pending": (Colors.text_tertiary(), "rgba(0,0,0,0.04)", "Pending"),
    "auto_accepted": (Colors.SUCCESS, Colors.SUCCESS_DIM, "Auto Accepted"),
    "human_review": (Colors.WARNING, Colors.WARNING_DIM, "Human Review"),
    "edge_case": (Colors.WARNING, Colors.WARNING_DIM, "Edge Case"),
    "reviewed": (Colors.ACCENT, Colors.ACCENT_DIM, "Reviewed"),
    "discarded": (Colors.DANGER, Colors.DANGER_DIM, "Discarded"),
    "auto_failure_tagged": (Colors.DANGER, Colors.DANGER_DIM, "Auto Failure Tagged"),
    "novel_failure": ("#7C3AED", "rgba(124,58,237,0.08)", "Novel Failure"),
    "failure_confirmed": (Colors.ACCENT, Colors.ACCENT_DIM, "Failure Confirmed"),
}

ROUTE_STYLES = {
    "history": (Colors.SUCCESS, Colors.SUCCESS_DIM, "History Inherited"),
    "llm": (Colors.ACCENT, Colors.ACCENT_DIM, "LLM (RAG)"),
    "low_similarity": (Colors.WARNING, Colors.WARNING_DIM, "Low Similarity"),
    "known_failure": (Colors.DANGER, Colors.DANGER_DIM, "Known Failure"),
    "rag_diagnosis": (Colors.ACCENT, Colors.ACCENT_DIM, "RAG Diagnosis"),
    "novel_failure": ("#7C3AED", "rgba(124,58,237,0.08)", "Novel Failure"),
    "consensus": (Colors.SUCCESS, Colors.SUCCESS_DIM, "Consensus"),
    "audit_inconclusive": (Colors.WARNING, Colors.WARNING_DIM, "Inconclusive"),
}

DISCARDED_COLOR = Colors.DANGER
DISCARDED_DIM = Colors.DANGER_DIM

# ---- Pipeline stage thresholds ----
QUALITY_MIN_WIDTH = 200
QUALITY_MIN_HEIGHT = 200
QUALITY_MIN_COVERAGE = 0.01
QUALITY_MAX_COVERAGE = 0.95

TAG_CONFIDENCE_HIGH = 0.55
TAG_CONFIDENCE_LOW = 0.25
TAG_AGREEMENT_HIGH = 0.4
TAG_AGREEMENT_LOW = 0.1


def get_pipeline_thresholds() -> dict:
    """ Pull the root pipeline thresholds so the dashboard can display the
    exact gates the practitioner is operating against."""
    import config as root_config
    return {
        "Retrieval (LLM route)": root_config.THRESHOLD,
        "Tag history inheritance": root_config.TAG_HISTORY_THRESHOLD,
        "Known failure cluster": root_config.KNOWN_FAILURE_THRESHOLD,
        "Novelty cutoff": root_config.NOVELTY_THRESHOLD,
        "Consensus": root_config.CONSENSUS_THRESHOLD,
        "Severity escalation": root_config.SEVERITY_ESCALATION_THRESHOLD,
        "Failure confidence": root_config.FAILURE_CONFIDENCE_THRESHOLD,
    }

# ---- Agent confidence weights ----
LLM_W_SIMILARITY = 0.6
LLM_W_TAG_AGREEMENT = 0.4

AGENT_W_LLM_CONFIDENCE = 0.55
AGENT_W_QUALITY_SCORE = 0.20
AGENT_W_EVIDENCE_STRENGTH = 0.25

# Severity weights (must sum to 1.0)
SEV_W_FREQUENCY = 0.3
SEV_W_CONFIDENCE_GAP = 0.4
SEV_W_IMPACT = 0.3


def coco_image_url(coco_image_id: int) -> str:
    """ Construct a COCO train2017 image URL from an image ID."""
    return f"http://images.cocodataset.org/train2017/{coco_image_id:012d}.jpg"


def local_image_url(image_path: str) -> str:
    """Convert a local filesystem path to a base64 data URI.

    This avoids all static-serving complexity — the image is embedded
    directly in the HTML and works regardless of how Streamlit is run.
    Falls back to a placeholder if the file is missing.
    """
    import base64, os
    from pathlib import Path

    if not image_path or image_path.startswith("http"):
        return image_path or ""

    # Strip /app/static/ prefix if present (from old pipeline_to_dashboard)
    if image_path.startswith("/app/static/"):
        filename = image_path.replace("/app/static/", "")
        image_path = str(Path("images") / filename)

    path = Path(image_path)
    if not path.exists():
        # Try relative to project root
        for candidate in [Path("images") / path.name, path]:
            if candidate.exists():
                path = candidate
                break
        else:
            return ""

    try:
        ext = path.suffix.lower().lstrip(".")
        mime = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "webp": "webp"}.get(ext, "jpeg")
        data = base64.b64encode(path.read_bytes()).decode()
        return f"data:image/{mime};base64,{data}"
    except Exception:
        return ""


def inject_custom_css():
    """Return CSS string for Streamlit markdown injection."""
    return f"""
    <style>
        @import url('{Typography.GOOGLE_FONTS_URL}');

        /* ---- Global Reset ---- */
        .stApp {{
            background-color: {Colors.BACKGROUND};
        }}
        
        .stApp > header {{
            background-color: transparent !important;
        }}

        /* Hide Streamlit's default top padding */
        .block-container {{
            padding-top: 2rem !important;
            padding-bottom: 2rem !important;
            max-width: 1400px !important;
        }}

        /* ---- Typography ---- */
        h1, h2, h3 {{
            font-family: {Typography.HEADING_FAMILY} !important;
            font-weight: {Typography.HEADING_WEIGHT} !important;
            color: {Colors.text_primary()} !important;
            letter-spacing: -0.01em !important;
        }}

        p, span, div, label, .stMarkdown, li {{
            font-family: {Typography.BODY_FAMILY} !important;
            color: {Colors.text_secondary()};
        }}

        /* ---- Sidebar ---- */
        section[data-testid="stSidebar"] {{
            background-color: #F9FAFB !important;
            border-right: 1px solid {Colors.BORDER} !important;
        }}

        section[data-testid="stSidebar"] .stButton > button {{
            background: transparent !important;
            border: none !important;
            color: {Colors.text_secondary()} !important;
            font-family: {Typography.BODY_FAMILY} !important;
            font-size: 14px !important;
            font-weight: 400 !important;
            text-align: left !important;
            padding: 10px 16px !important;
            border-radius: 6px !important;
            transition: color 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
            letter-spacing: 0.01em !important;
        }}

        section[data-testid="stSidebar"] .stButton > button:hover {{
            color: {Colors.text_primary()} !important;
        }}
        
        /* ---- Force Sidebar Typography Consistency ---- */
        section[data-testid="stSidebar"] * {{
            font-family: {Typography.BODY_FAMILY} !important;
        }}

        section[data-testid="stSidebar"] label {{
            font-family: {Typography.BODY_FAMILY} !important;
            font-weight: 500 !important;
            font-size: 13px !important;
            color: rgba(0,0,0,0.65) !important;
        }}

        /* ---- Buttons ---- */
        .stButton > button {{
            font-family: {Typography.BODY_FAMILY} !important;
            font-size: 13px !important;
            font-weight: 500 !important;
            letter-spacing: 0.02em !important;
            border-radius: 6px !important;
            padding: 8px 20px !important;
            transition: border-color 0.2s cubic-bezier(0.4, 0, 0.2, 1),
                        color 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
            border: 1px solid {Colors.border_rest()} !important;
            background: {Colors.SURFACE} !important;
            color: {Colors.text_secondary()} !important;
        }}

        .stButton > button:hover {{
            border-color: {Colors.border_hover()} !important;
            color: {Colors.text_primary()} !important;
        }}

        .stButton > button[kind="primary"],
        .stButton > button[data-testid="stBaseButton-primary"] {{
            background: {Colors.ACCENT} !important;
            color: {Colors.BACKGROUND} !important;
            border-color: {Colors.ACCENT} !important;
            font-weight: 600 !important;
        }}

        .stButton > button[kind="primary"]:hover,
        .stButton > button[data-testid="stBaseButton-primary"]:hover {{
            opacity: 0.9 !important;
        }}

        /* Compact style for buttons in the triage-queue grid: Accept / Reject /
         Open live in a 3-sub-column block inside the 4-column grid column, so
         targeting nested horizontal blocks keeps them tight without touching
         other buttons. */
        div[data-testid="stHorizontalBlock"] div[data-testid="stHorizontalBlock"] .stButton > button {{
            font-size: 11px !important;
            padding: 4px 6px !important;
            min-height: 28px !important;
            letter-spacing: 0.01em !important;
        }}

        /* ---- Inputs ---- */
        .stMultiSelect, .stTextArea, .stTextInput {{
            font-family: {Typography.BODY_FAMILY} !important;
        }}

        .stMultiSelect > div > div,
        .stTextArea > div > div > textarea,
        .stTextInput > div > div > input {{
            background-color: {Colors.SURFACE} !important;
            border-color: {Colors.border_rest()} !important;
            color: {Colors.text_primary()} !important;
            border-radius: 6px !important;
            font-size: 13px !important;
            transition: border-color 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
        }}

        .stMultiSelect > div > div:focus-within,
        .stTextArea > div > div > textarea:focus,
        .stTextInput > div > div > input:focus {{
            border-color: {Colors.ACCENT} !important;
            box-shadow: 0 0 0 1px {Colors.ACCENT_DIM} !important;
        }}

        /* ---- Cards ---- */
        .event-card {{
            background: {Colors.SURFACE};
            border: 1px solid {Colors.border_rest()};
            border-radius: 10px;
            padding: {Spacing.CARD_PADDING}px;
            margin-bottom: {Spacing.CARD_GAP}px;
            contain: layout style paint;
            transition: border-color 0.25s cubic-bezier(0.4, 0, 0.2, 1);
        }}
        
        .event-card,
        .metric-card,
        .grid-card,
        .evidence-card {{
            background: #FFFFFF;
            border: 1px solid {Colors.BORDER};
        }}

        .event-card:hover {{
            border-color: {Colors.border_hover()};
        }}

        /* ---- Tag Pills ---- */
        .tag-pill {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 4px;
            font-size: 11px;
            font-family: {Typography.MONO_FAMILY};
            font-weight: 400;
            letter-spacing: 0.03em;
            margin: 2px 4px 2px 0;
        }}

        .tag-pill-default {{
            background: {Colors.ACCENT_DIM};
            color: {Colors.ACCENT};
            border: 1px solid rgba(31, 78, 121, 0.15);
        }}

        .tag-pill-danger {{
            background: {Colors.DANGER_DIM};
            color: {Colors.DANGER};
            border: 1px solid rgba(220, 38, 38, 0.15);
        }}

        .tag-pill-warning {{
            background: {Colors.WARNING_DIM};
            color: {Colors.WARNING};
            border: 1px solid rgba(217, 119, 6, 0.15);
        }}

        .tag-pill-success {{
            background: {Colors.SUCCESS_DIM};
            color: {Colors.SUCCESS};
            border: 1px solid rgba(22, 163, 74, 0.15);
        }}

        /* ---- Confidence Bar ---- */
        .confidence-bar {{
            height: 3px;
            border-radius: 1.5px;
            background: rgba(0, 0, 0, 0.06);
            overflow: hidden;
        }}

        .confidence-fill {{
            height: 100%;
            border-radius: 1.5px;
            background: {Colors.ACCENT};
        }}

        /* ---- Metric Cards ---- */
        .metric-card {{
            background: {Colors.SURFACE};
            border: 1px solid {Colors.border_rest()};
            border-radius: 10px;
            padding: 28px 24px;
            text-align: left;
            contain: layout style paint;
        }}

        /* ---- Section Titles ---- */
        .section-title {{
            font-family: {Typography.HEADING_FAMILY};
            font-weight: {Typography.HEADING_WEIGHT};
            font-size: 22px;
            color: {Colors.text_primary()};
            margin-bottom: 20px;
            letter-spacing: -0.01em;
        }}

        .section-subtitle {{
            font-family: {Typography.BODY_FAMILY};
            font-weight: 400;
            font-size: 13px;
            color: {Colors.text_tertiary()};
            margin-top: -12px;
            margin-bottom: 24px;
            letter-spacing: 0.01em;
        }}

        /* ---- Image Container ---- */
        .image-container {{
            border-radius: 10px;
            overflow: hidden;
            border: 1px solid {Colors.border_rest()};
            background: {Colors.SURFACE};
            contain: layout style paint;
        }}

        .image-container img {{
            width: 100%;
            height: auto;
            display: block;
        }}

        /* ---- Stat Row ---- */
        .stat-grid {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 1px;
            background: {Colors.border_rest()};
            border-radius: 10px;
            overflow: hidden;
            margin: 16px 0;
            contain: layout style paint;
        }}

        .stat-cell {{
            background: {Colors.SURFACE};
            padding: 16px 20px;
            text-align: center;
        }}

        .stat-cell:first-child {{
            border-radius: 10px 0 0 10px;
        }}

        .stat-cell:last-child {{
            border-radius: 0 10px 10px 0;
        }}

        .stat-value {{
            font-family: {Typography.HEADING_FAMILY};
            font-size: 24px;
            font-weight: 600;
            color: {Colors.text_primary()};
            line-height: 1;
        }}

        .stat-label {{
            font-family: {Typography.BODY_FAMILY};
            font-size: 11px;
            font-weight: 400;
            color: {Colors.text_tertiary()};
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-top: 6px;
        }}

        /* ---- Audit Table ---- */
        .audit-header {{
            display: grid;
            grid-template-columns: 140px 90px 90px 90px 1fr 1fr;
            gap: 12px;
            padding: 12px 20px;
            border-bottom: 1px solid {Colors.border_rest()};
            font-size: 11px;
            font-family: {Typography.BODY_FAMILY};
            font-weight: 500;
            color: {Colors.text_tertiary()};
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}

        .audit-row {{
            display: grid;
            grid-template-columns: 140px 90px 90px 90px 1fr 1fr;
            gap: 12px;
            padding: 14px 20px;
            border-bottom: 1px solid rgba(0, 0, 0, 0.06);
            font-size: 13px;
            contain: layout style paint;
        }}

        /* ---- Status Indicators ---- */
        .status-dot {{
            display: inline-block;
            width: 6px;
            height: 6px;
            border-radius: 50%;
            margin-right: 6px;
            vertical-align: middle;
        }}

        /* ---- Divider ---- */
        .divider {{
            height: 1px;
            background: {Colors.border_rest()};
            margin: 32px 0;
        }}

        /* ---- Queue Counter ---- */
        .queue-badge {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            min-width: 20px;
            height: 20px;
            border-radius: 10px;
            background: {Colors.ACCENT_DIM};
            color: {Colors.ACCENT};
            font-size: 11px;
            font-weight: 600;
            font-family: {Typography.BODY_FAMILY};
            padding: 0 6px;
        }}

        /* ---- Evidence Mini Card ---- */
        .evidence-card {{
            background: {Colors.SURFACE};
            border: 1px solid {Colors.border_rest()};
            border-radius: 8px;
            padding: 16px;
            margin-bottom: 10px;
            contain: layout style paint;
        }}

        /* ---- Similarity Arc ---- */
        .sim-bar {{
            height: 2px;
            border-radius: 1px;
            background: rgba(0, 0, 0, 0.06);
            overflow: hidden;
            margin-top: 8px;
        }}

        .sim-fill {{
            height: 100%;
            border-radius: 1px;
        }}

        /* ---- Hide Streamlit Branding ---- */
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        header[data-testid="stHeader"] {{background: transparent !important;}}

        /* ---- Scrollbar ---- */
        ::-webkit-scrollbar {{
            width: 6px;
        }}
        ::-webkit-scrollbar-track {{
            background: transparent;
        }}
        ::-webkit-scrollbar-thumb {{
            background: rgba(0, 0, 0, 0.10);
            border-radius: 3px;
        }}
        ::-webkit-scrollbar-thumb:hover {{
            background: rgba(0, 0, 0, 0.18);
        }}

        /* ---- Sidebar toggle: hide broken Material Icon ligatures ---- */
        [data-testid="collapsedControl"],
        [data-testid="stSidebarCollapseButton"] button,
        button[kind="header"] {{
            color: transparent !important;
            font-size: 0 !important;
            width: 24px !important;
            height: 24px !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            background: {Colors.SURFACE} !important;
            border: 1px solid {Colors.border_rest()} !important;
            border-radius: 6px !important;
        }}
        [data-testid="collapsedControl"]::after,
        [data-testid="stSidebarCollapseButton"] button::after {{
            content: "\u2039";
            color: {Colors.text_tertiary()};
            font-size: 16px;
        }}
        [data-testid="collapsedControl"]::after {{
            content: "\u203A";
        }}

        /* Hide all Material Symbols ligature text in Streamlit controls */
        .material-symbols-rounded,
        span[data-testid="stIconMaterial"] {{
            font-size: 0 !important;
            color: transparent !important;
        }}

        /* ---- Grid Cards ---- */
        .grid-card {{
            background: {Colors.SURFACE};
            border: 1px solid {Colors.border_rest()};
            border-radius: 10px;
            padding: 12px;
            contain: layout style paint;
            transition: border-color 0.25s cubic-bezier(0.4, 0, 0.2, 1);
            cursor: pointer;
        }}

        .grid-card:hover {{
            border-color: {Colors.border_hover()};
        }}

        .grid-card-selected {{
            border-color: {Colors.ACCENT} !important;
        }}

        .grid-card img {{
            width: 100%;
            aspect-ratio: 4 / 3;
            object-fit: cover;
            border-radius: 6px;
            display: block;
        }}

        /* ---- Agent Decision Badge ---- */
        .agent-badge {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 11px;
            font-family: {Typography.MONO_FAMILY};
            font-weight: 400;
            letter-spacing: 0.03em;
        }}

        /* ---- Batch Action Bar ---- */
        .batch-bar {{
            background: {Colors.SURFACE_RAISED};
            border: 1px solid {Colors.border_rest()};
            border-radius: 8px;
            padding: 12px 20px;
            margin-bottom: 16px;
            display: flex;
            align-items: center;
            gap: 12px;
        }}

        /* ---- Progress Segments ---- */
        .progress-container {{
            display: flex;
            height: 8px;
            border-radius: 4px;
            overflow: hidden;
            background: rgba(0, 0, 0, 0.06);
            margin: 8px 0 16px 0;
        }}

        .progress-segment {{
            height: 100%;
            transition: width 0.3s ease;
        }}

        /* ---- Change History Timeline ---- */
        .timeline-node {{
            position: relative;
            padding: 16px 20px 16px 32px;
            border-left: 2px solid {Colors.border_rest()};
            margin-left: 8px;
        }}

        .timeline-node::before {{
            content: "";
            position: absolute;
            left: -5px;
            top: 20px;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: {Colors.ACCENT};
        }}

        .timeline-node:last-child {{
            border-left-color: transparent;
        }}
    </style>
    """