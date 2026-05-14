from __future__ import annotations

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
LOCAL_ARTIFACTS_DIR = ROOT_DIR / "local_artifacts"
MODEL_PATH = LOCAL_ARTIFACTS_DIR / "models" / "best_transformer_masked.pth"
FEATURE_STATS_PATH = LOCAL_ARTIFACTS_DIR / "data" / "feature_scaler_stats.npz"
TARGET_STATS_PATH = LOCAL_ARTIFACTS_DIR / "data" / "target_scaler_stats.npz"
FEATURES_PATH = LOCAL_ARTIFACTS_DIR / "data" / "data_features.npy"
LABELS_PATH = LOCAL_ARTIFACTS_DIR / "data" / "data_labels.npy"
MASK_PATH = LOCAL_ARTIFACTS_DIR / "data" / "data_mask.npy"
DATABASE_PATH = LOCAL_ARTIFACTS_DIR / "database" / "main_database.db"

CORPUS_DIR = ROOT_DIR / "corpus"
RAW_CORPUS_DIR = CORPUS_DIR / "raw" / "official"
INDEX_CORPUS_DIR = CORPUS_DIR / "index"
OFFICIAL_CHUNKS_PATH = INDEX_CORPUS_DIR / "official_chunks.json"
OFFICIAL_EMBEDDINGS_PATH = INDEX_CORPUS_DIR / "official_embeddings.npy"
OFFICIAL_EMBEDDINGS_META_PATH = INDEX_CORPUS_DIR / "official_embeddings_meta.json"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

MAX_SEQ_LEN = 10

PART_ITEM_GROUPS = {
    "part_i": ["NP1SLPN", "NP1SLPD", "NP1PAIN", "NP1URIN", "NP1CNST", "NP1LTHD", "NP1FATG"],
    "part_ii": [
        "NP2SPCH",
        "NP2SALV",
        "NP2SWAL",
        "NP2EAT",
        "NP2DRES",
        "NP2HYGN",
        "NP2HWRT",
        "NP2HOBB",
        "NP2TURN",
        "NP2TRMR",
        "NP2RISE",
        "NP2WALK",
        "NP2FREZ",
    ],
    "part_iii": [
        "NP3SPCH",
        "NP3FACXP",
        "NP3RIGN",
        "NP3RIGRU",
        "NP3RIGLU",
        "NP3RIGRL",
        "NP3RIGLL",
        "NP3FTAPR",
        "NP3FTAPL",
        "NP3HMOVR",
        "NP3HMOVL",
        "NP3PRSPR",
        "NP3PRSPL",
        "NP3TTAPR",
        "NP3TTAPL",
        "NP3LGAGR",
        "NP3LGAGL",
        "NP3RISNG",
        "NP3GAIT",
        "NP3FRZGT",
        "NP3PSTBL",
        "NP3POSTR",
        "NP3BRADY",
        "NP3PTRMR",
        "NP3PTRML",
        "NP3KTRMR",
        "NP3KTRML",
        "NP3RTARU",
        "NP3RTALU",
        "NP3RTARL",
        "NP3RTALL",
        "NP3RTALJ",
        "NP3RTCON",
    ],
    "part_iv": ["NP4FLCTI", "NP4FLCTX", "NP4DYSTN", "NP4DYSTNDEN", "NP4DYSTNNUM", "NP4DYSTNPCT"],
}

PART_TOTAL_FIELDS = {
    "part_i": "NP1PTOT",
    "part_ii": "NP2PTOT",
    "part_iii": "NP3TOT",
    "part_iv": "NP4TOT",
}

PART_DESCRIPTIONS = {
    "part_i": "Non-motor experiences of daily living",
    "part_ii": "Motor experiences of daily living",
    "part_iii": "Motor examination",
    "part_iv": "Motor complications",
}

FIELD_LABELS = {
    "NP1SLPN": "Trouble sleeping at night",
    "NP1SLPD": "Feeling sleepy during the day",
    "NP1PAIN": "Pain and other uncomfortable feelings",
    "NP1URIN": "Urinary problems",
    "NP1CNST": "Constipation problems",
    "NP1LTHD": "Light-headedness on standing",
    "NP1FATG": "Fatigue",
    "NP2SPCH": "Speech difficulties",
    "NP2SALV": "Drooling or saliva problems",
    "NP2SWAL": "Chewing and swallowing problems",
    "NP2EAT": "Difficulties eating tasks",
    "NP2DRES": "Difficulties dressing",
    "NP2HYGN": "Personal hygiene difficulties",
    "NP2HWRT": "Handwriting difficulties",
    "NP2HOBB": "Difficulty doing hobbies and activities",
    "NP2TURN": "Difficulty turning in bed",
    "NP2TRMR": "Tremor impact on daily life",
    "NP2RISE": "Difficulty getting out of bed, car, or deep chair",
    "NP2WALK": "Walking and balance difficulties",
    "NP2FREZ": "Freezing episodes while walking",
    "NP3SPCH": "Speech exam score",
    "NP3FACXP": "Facial expression changes",
    "NP3RIGN": "Neck rigidity",
    "NP3RIGRU": "Right upper limb rigidity",
    "NP3RIGLU": "Left upper limb rigidity",
    "NP3RIGRL": "Right lower limb rigidity",
    "NP3RIGLL": "Left lower limb rigidity",
    "NP3FTAPR": "Right finger tapping",
    "NP3FTAPL": "Left finger tapping",
    "NP3HMOVR": "Right hand movements",
    "NP3HMOVL": "Left hand movements",
    "NP3PRSPR": "Right hand pronation-supination",
    "NP3PRSPL": "Left hand pronation-supination",
    "NP3TTAPR": "Right toe tapping",
    "NP3TTAPL": "Left toe tapping",
    "NP3LGAGR": "Right leg agility",
    "NP3LGAGL": "Left leg agility",
    "NP3RISNG": "Arising from chair",
    "NP3GAIT": "Gait exam score",
    "NP3FRZGT": "Freezing of gait exam score",
    "NP3PSTBL": "Postural stability",
    "NP3POSTR": "Posture",
    "NP3BRADY": "Body bradykinesia",
    "NP3PTRMR": "Postural tremor, right hand",
    "NP3PTRML": "Postural tremor, left hand",
    "NP3KTRMR": "Kinetic tremor, right hand",
    "NP3KTRML": "Kinetic tremor, left hand",
    "NP3RTARU": "Rest tremor amplitude, right upper limb",
    "NP3RTALU": "Rest tremor amplitude, left upper limb",
    "NP3RTARL": "Rest tremor amplitude, right lower limb",
    "NP3RTALL": "Rest tremor amplitude, left lower limb",
    "NP3RTALJ": "Rest tremor amplitude, lip or jaw",
    "NP3RTCON": "Constancy of rest tremor",
    "NP4FLCTI": "Time spent with movement fluctuations",
    "NP4FLCTX": "Functional impact of movement fluctuations",
    "NP4DYSTN": "Time spent with painful dyskinesia",
    "NP4DYSTNDEN": "Days with dyskinesia",
    "NP4DYSTNNUM": "Episodes of dyskinesia",
    "NP4DYSTNPCT": "Percent of day with dyskinesia",
}

SEX_OPTIONS = {
    "Female": 0.0,
    "Male": 1.0,
}

OFFICIAL_SOURCE_MANIFEST = [
    {
        "id": "medlineplus_pd_overview",
        "title": "MedlinePlus Parkinson's Disease Overview",
        "url": "https://medlineplus.gov/parkinsonsdisease.html",
    },
    {
        "id": "medlineplus_pd_explained",
        "title": "NIH MedlinePlus Magazine Parkinson's Disease Explained",
        "url": "https://magazine.medlineplus.gov/article/parkinsons-disease-explained",
    },
    {
        "id": "ppmi_about",
        "title": "PPMI About",
        "url": "https://www.ppmi-info.org/about-ppmi",
    },
    {
        "id": "ppmi_data",
        "title": "PPMI Data Dashboard Overview",
        "url": "https://www.ppmi-info.org/access-data-specimens/data",
    },
    {
        "id": "mds_updrs_overview",
        "title": "MDS-UPDRS Overview",
        "url": "https://www.movementdisorders.org/MDS/MDS-Rating-Scales/MDS-Unified-Parkinsons-Disease-Rating-Scale-MDS-UPDRS.htm?e-page-5234398=6",
    },
]

APP_CSS = """
<style>
:root {
  --paper: #fff7ef;
  --paper-deep: #f7ead7;
  --surface: rgba(255, 252, 246, 0.86);
  --surface-strong: rgba(255, 248, 238, 0.96);
  --ink: #1f2430;
  --muted: #6c6a73;
  --accent: #e85d3f;
  --accent-2: #1f8a70;
  --accent-3: #f3b43f;
  --accent-soft: rgba(232, 93, 63, 0.14);
  --line: rgba(31, 36, 48, 0.12);
  --shadow: 0 20px 45px rgba(116, 74, 36, 0.12);
}
.stApp {
  background:
    radial-gradient(circle at top left, rgba(232, 93, 63, 0.16), transparent 26%),
    radial-gradient(circle at 85% 10%, rgba(31, 138, 112, 0.16), transparent 24%),
    radial-gradient(circle at 50% 100%, rgba(243, 180, 63, 0.18), transparent 28%),
    linear-gradient(180deg, var(--paper), var(--paper-deep) 100%);
  color: var(--ink);
}
[data-testid="stAppViewContainer"] {
  color: var(--ink);
}
[data-testid="stHeader"] {
  background: rgba(255, 247, 239, 0.72);
  backdrop-filter: blur(8px);
}
[data-testid="stSidebar"] {
  background:
    linear-gradient(180deg, rgba(31, 138, 112, 0.10), rgba(232, 93, 63, 0.06)),
    rgba(255, 250, 244, 0.94);
  border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] * {
  color: var(--ink);
}
.hero-card {
  background:
    linear-gradient(135deg, rgba(255, 255, 255, 0.86), rgba(255, 244, 232, 0.92)),
    var(--surface);
  border: 1px solid var(--line);
  border-radius: 28px;
  padding: 1.4rem 1.4rem;
  box-shadow: var(--shadow);
  backdrop-filter: blur(8px);
  position: relative;
  overflow: hidden;
}
.hero-card::after {
  content: "";
  position: absolute;
  inset: auto -8% -40% auto;
  width: 320px;
  height: 320px;
  background: radial-gradient(circle, rgba(31, 138, 112, 0.18), transparent 62%);
  pointer-events: none;
}
.hero-card h1 {
  font-size: 2.8rem;
  margin: 0 0 0.4rem 0;
  letter-spacing: -0.03em;
  color: var(--ink);
  line-height: 1.02;
}
.hero-card p {
  color: var(--muted);
  margin-bottom: 0;
  font-size: 1.08rem;
  max-width: 80rem;
}
.section-heading {
  margin: 0.4rem 0 1rem 0;
}
.section-heading .eyebrow {
  display: inline-block;
  padding: 0.3rem 0.62rem;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: white;
  background: linear-gradient(90deg, var(--accent), var(--accent-2));
  box-shadow: 0 10px 22px rgba(232, 93, 63, 0.22);
}
.section-heading h3 {
  margin: 0.6rem 0 0.2rem 0;
  font-size: 2rem;
  line-height: 1.05;
  color: var(--ink);
}
.section-heading p {
  margin: 0;
  color: var(--muted);
  font-size: 1rem;
}
[data-testid="stVerticalBlock"] > [style*="flex-direction: column;"] > [data-testid="stVerticalBlockBorderWrapper"] {
  background: transparent;
}
[data-testid="stNumberInput"],
[data-testid="stSelectbox"],
[data-testid="stDateInput"],
[data-testid="stSlider"],
[data-testid="stDataFrame"],
[data-testid="stButton"] > button,
[data-testid="stMarkdownContainer"] table {
  color: var(--ink);
}
[data-testid="stNumberInput"] label,
[data-testid="stSelectbox"] label,
[data-testid="stDateInput"] label,
[data-testid="stSlider"] label,
.stDateInput label,
.stNumberInput label,
.stSelectbox label,
.stSlider label,
.stCaption,
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
  color: var(--ink) !important;
}
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4 {
  color: var(--ink) !important;
}
.stCaption {
  color: var(--muted) !important;
}
.st-emotion-cache-ue6h4q,
.st-emotion-cache-16txtl3,
.st-emotion-cache-pkbazv {
  color: var(--ink) !important;
}
[data-baseweb="input"] > div,
[data-baseweb="base-input"] {
  background: linear-gradient(180deg, rgba(255,255,255,0.92), rgba(255,246,236,0.96)) !important;
  border: 1px solid rgba(232, 93, 63, 0.24) !important;
  border-radius: 16px !important;
  box-shadow: 0 8px 18px rgba(232, 93, 63, 0.08);
}
[data-baseweb="input"] input,
[data-baseweb="input"] span {
  color: var(--ink) !important;
}
[data-baseweb="select"] {
  color: var(--ink) !important;
}
[data-baseweb="select"] > div {
  background: rgba(255, 251, 246, 0.98) !important;
  border: 1px solid rgba(232, 93, 63, 0.24) !important;
  border-radius: 16px !important;
  box-shadow: 0 8px 18px rgba(232, 93, 63, 0.08);
}
[data-baseweb="select"] * {
  color: var(--ink) !important;
}
[data-baseweb="popover"],
[data-baseweb="popover"] *,
[role="listbox"],
[role="listbox"] *,
[role="option"],
[role="option"] * {
  color: var(--ink) !important;
  background: white;
}
[data-testid="stSlider"] [role="slider"] {
  background: var(--accent) !important;
  border-color: var(--accent) !important;
}
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"] {
  background: linear-gradient(90deg, var(--accent), var(--accent-3)) !important;
}
[data-testid="stButton"] > button {
  background: linear-gradient(90deg, var(--accent), #ff7a59) !important;
  color: white !important;
  border: none !important;
  border-radius: 16px !important;
  font-weight: 700 !important;
  box-shadow: 0 14px 26px rgba(232, 93, 63, 0.22);
}
[data-testid="stButton"] > button:hover {
  background: linear-gradient(90deg, #d94e30, #f26f4d) !important;
}
[data-testid="stDataFrame"] {
  background: var(--surface-strong);
  border: 1px solid var(--line);
  border-radius: 18px;
  padding: 0.35rem;
  box-shadow: var(--shadow);
}
[data-testid="stDataFrame"] [role="columnheader"] {
  background: linear-gradient(90deg, rgba(31, 138, 112, 0.92), rgba(23, 101, 135, 0.92)) !important;
  color: white !important;
}
[data-testid="stDataFrame"] [role="gridcell"],
[data-testid="stDataFrame"] [role="rowheader"] {
  background: rgba(255, 252, 247, 0.96) !important;
  color: var(--ink) !important;
}
[data-testid="stDataEditor"] [role="columnheader"] {
  background: linear-gradient(90deg, rgba(31, 138, 112, 0.92), rgba(30, 90, 132, 0.92)) !important;
  color: white !important;
}
[data-testid="stDataEditor"] [role="gridcell"],
[data-testid="stDataEditor"] [role="rowheader"] {
  background: rgba(255, 251, 245, 0.98) !important;
  color: var(--ink) !important;
}
[data-testid="stDataEditor"] input {
  color: var(--ink) !important;
}
.result-card {
  background: linear-gradient(180deg, rgba(255,255,255,0.86), rgba(255,248,240,0.94));
  border: 1px solid var(--line);
  border-radius: 22px;
  padding: 1rem 1.1rem;
  box-shadow: var(--shadow);
  margin-bottom: 1rem;
}
.metric-card {
  background: linear-gradient(180deg, rgba(255,255,255,0.94), rgba(255,245,233,0.98));
  border: 1px solid rgba(232, 93, 63, 0.12);
  border-radius: 22px;
  padding: 0.9rem 1rem;
  min-height: 120px;
  box-shadow: var(--shadow);
}
.metric-card .label {
  color: var(--accent-2);
  font-size: 0.85rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  font-weight: 800;
}
.metric-card .value {
  color: var(--ink);
  font-size: 2rem;
  font-weight: 700;
  margin-top: 0.3rem;
}
.metric-card .note {
  color: var(--muted);
  font-size: 0.92rem;
}
.source-chip {
  display: inline-block;
  padding: 0.2rem 0.55rem;
  border-radius: 999px;
  background: var(--accent-soft);
  color: var(--accent);
  margin: 0.15rem 0.3rem 0.15rem 0;
  font-size: 0.85rem;
}
</style>
"""
