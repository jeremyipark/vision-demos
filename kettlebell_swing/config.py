"""Params for the kettlebell-swing run: pose, SAM track, arc velocity, reps.

Edit values here, then run `python main.py`.
"""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

# ── Input ────────────────────────────────────────────────────────────────────
INPUT = DATA_DIR / "input"
VIDEO_EXTENSIONS = (".mov", ".mp4", ".m4v", ".avi", ".mkv")

# ── Conversion (.mov -> .mp4) ────────────────────────────────────────────────
INFERENCE_HEIGHT = 1080
EXPORT_HEIGHT = 1080
TRIM_SECONDS = None
CONVERT_CRF = 23
FORCE_RECONVERT = False

# ── HDR ──────────────────────────────────────────────────────────────────────
TONEMAP = "auto"
TONEMAP_ALGORITHM = "bt.2446a"
TONEMAP_INFERENCE = False

# ── Gateway ──────────────────────────────────────────────────────────────────
OPENAI_BASE_URL = "https://gateway.vlm.run/v1/openai"
VIDEO_REQUEST_TIMEOUT = 1800.0
REUSE_POSES = True
REUSE_KETTLEBELL = True

# ── Pose: ViTPose ────────────────────────────────────────────────────────────
POSE_MODEL = "usyd-community/vitpose-plus-large"
EVERY_FRAME = True
VIDEO_FPS = 2.0
VIDEO_MAX_FRAMES = None
PRECISION = 4
MAX_PERSONS = 1
PERSON_IOU_THRESHOLD = 0.6

DRAW_FACE = False
DRAW_JOINTS = None          # full body (hands matter for the kettlebell)
LINE_THICKNESS = 3
POINT_RADIUS = 4

# ── Person-height ruler ──────────────────────────────────────────────────────
# Standing height: the pixels → meters ruler. Set yours; this is the demo athlete's.
PERSON_HEIGHT_CM = 179.0    # 5'10.5"
PERSON_HEIGHT_M = PERSON_HEIGHT_CM / 100.0
SCALE_MIN_SCORE = 0.3
EYE_TO_ANKLE_FRACTION = 0.90   # of standing height: what the keypoints actually span
SCALE_UPRIGHT_PERCENTILE = 90   # tallest moments ≈ standing

# The bell's mass: label, and the m in the power calculation.
KETTLEBELL_WEIGHT_LB = 53.0
KETTLEBELL_WEIGHT_KG = round(KETTLEBELL_WEIGHT_LB / 2.2046226218, 2)

# ── Kettlebell: SAM 3.1 ──────────────────────────────────────────────────────
KETTLEBELL_MODEL = "facebook/sam3.1"
# Try "black kettlebell" first; fall back to "kettlebell" via --prompt.
KETTLEBELL_PROMPT = "black kettlebell"
# Every frame, for a smooth arc.
KETTLEBELL_TRACK_STRIDE = 1
KETTLEBELL_TRACK_MAX_FRAMES = 128
KETTLEBELL_MIN_SCORE = 0.45
KETTLEBELL_MIN_AREA_FRACTION = 0.25
KETTLEBELL_SIZE_TOLERANCE = 0.45   # (legacy; pieces are gated on area now)
# Prefer a detection near the wrists / inside the person box.
HAND_NEAR_WEIGHT = 0.75     # 0 = size-only, 1 = nearest-to-hands only
HAND_SEARCH_PAD = 0.35      # expand person bbox by this fraction when gating

# Fusion: one smooth path, pulled to SAM where it sees the bell, else to the hands.
FUSE_SMOOTHNESS = 2.0       # λ on the 2nd difference; higher = smoother arc
FUSE_PRIOR_WEIGHT = 0.25    # trust in the arm vs. a whole-bell SAM sample (=1)
FUSE_RESIDUAL_FRAMES = 15   # how fast the arm→bell correction may change

KETTLEBELL_COLOR = (79, 159, 14)        # BGR #0E9F4F darker green outline: apart from orange / blue limbs
KETTLEBELL_FILL_OPACITY = 0.28
BAR_PATH_SECONDS = 0.9
BAR_TRAIL_COLOR = (123, 183, 74)        # BGR #4AB77B trail: the outline lightened 25%
BAR_TRAIL_WIDTH = 9
BAR_TRAIL_TAPER = 0.18
BAR_TRAIL_OPACITY = 0.85
BAR_TRAIL_FADE = 1.35
BAR_TRAIL_GLOW = 2.6
BAR_TRAIL_GLOW_OPACITY = 0.28
BAR_TRAIL_SOFTNESS = 0.6

# ── Reps + velocity ──────────────────────────────────────────────────────────
SMOOTH_MEAN_FRAMES = 5
BASELINE_PERCENTILE = 10
REP_PEAK_FRACTION = 0.55
REP_RESET_FRACTION = 0.28
REP_FLOOR_FRACTION = 0.08
REP_ONSET_CM = 3.0
REP_LOCKOUT_FRACTION = 0.95
REP_MIN_HEIGHT_CM = 20.0
REP_SOURCE = "auto"         # "auto" | "kettlebell" | "hands"

# Hand-height fallback when SAM misses the bell (mean wrist y).
HANDS_MIN_SCORE = 0.3
HANDS_SMOOTH_FRAMES = 5
HANDS_ONSET_FRACTION = 0.10
HANDS_MIN_CM = 15.0
HANDS_MATCH_OVERLAP = 0.45

VELOCITY_SMOOTH_FRAMES = 3  # path is already smooth from the fusion

# ── Joint angles + bell power ────────────────────────────────────────────────
BIOMECH_ANGLE_SMOOTH = 5        # frames (box filter) on hip / knee / trunk angles
BIOMECH_BOTTOM_PAD_S = 0.25     # look this far before a rep's onset for its hinge bottom

# ── Layout (stacked: video on top, panel below) ──────────────────────────────
EXPORT_SQUARE = True        # panel_h = width - height → square social export
PANEL_HEADER_SIZE = 40
PANEL_ROW_SIZE = 24
PANEL_NOTE_SIZE = 18
PANEL_FONT = "auto"
PANEL_FONT_INDEX = None

CREDIT = []                 # e.g. [("LI", "Your Name"), ("X", "@you")]; or --li / --x
CREDIT_SIZE = 18
CREDIT_LINE_GAP = 6
CREDIT_MARGIN = 22
CREDIT_SEPARATION = 18
CREDIT_FOOTER = 36
CREDIT_COLOR = (180, 180, 180)
CREDIT_LABEL_COLOR = (120, 120, 120)
OUTPUT_CRF = 20

# ── Output ───────────────────────────────────────────────────────────────────
OUTPUT_DIR = DATA_DIR / "output"
CACHE_DIR = DATA_DIR / "cache"
RUN_STAMP_FORMAT = "%Y%m%d-%H%M%S"
