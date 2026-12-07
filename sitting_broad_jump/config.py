"""Params for the seated broad jump. Edit here, then run `python main.py`."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

# ── Input ────────────────────────────────────────────────────────────────────
# A clip, or a folder of clips (top level only). Each clip is one round.
INPUT = DATA_DIR / "input"
VIDEO_EXTENSIONS = (".mov", ".mp4", ".m4v", ".avi", ".mkv")

# ── Conversion (.mov -> .mp4) ────────────────────────────────────────────────
INFERENCE_HEIGHT = 1080   # what the models see; changing it re-runs both
EXPORT_HEIGHT = 1080      # output height in px; None keeps the source resolution
EXPORT_SQUARE = True      # EXPORT_HEIGHT wide too: clip on top, panel below
TRIM_SECONDS = None       # e.g. 10.0 for a quick test
CONVERT_CRF = 23
FORCE_RECONVERT = False

# ── HDR ──────────────────────────────────────────────────────────────────────
TONEMAP = "auto"              # "auto", "off" or "force"
TONEMAP_ALGORITHM = "bt.2446a"
TONEMAP_INFERENCE = True      # SAM finds the black plate better on tone-mapped frames

# ── Gateway ──────────────────────────────────────────────────────────────────
GATEWAY_BASE_URL = "https://gateway.vlm.run/v1/openai"
REQUEST_TIMEOUT = 1800.0
REUSE_POSES = True        # reuse cached replies when their inputs match
REUSE_PLATE = True

# ── Pose: ViTPose ────────────────────────────────────────────────────────────
POSE_MODEL = "usyd-community/vitpose-plus-large"
EVERY_FRAME = True
VIDEO_FPS = 2.0           # used only when EVERY_FRAME is False
VIDEO_MAX_FRAMES = None
PRECISION = 4
MAX_PERSONS = 1
PERSON_IOU_THRESHOLD = 0.6

DRAW_FACE = False
# Hide the skeleton once the body is cut off by the frame's side: ViTPose still places
# every joint, guessing the hidden ones, and the skeleton warps. Measurement is unaffected.
EDGE_HIDE_MIN_SCORE = 0.7         # box on the edge and mean joint score under this
LINE_THICKNESS = 3        # px at 720 px wide; scales with the export
POINT_RADIUS = 4

# BGR, shared with the other demos.
SKELETON_COLORS = {
    "left_arm":  (238, 211, 34),    # #22D3EE
    "right_arm": (241, 102, 99),    # #6366F1
    "left_leg":  (249, 121, 232),   # #E879F9
    "right_leg": (133, 113, 251),   # #FB7185
    "torso":     (225, 213, 203),   # #CBD5E1
}

# ── Plate: SAM 3.1 ───────────────────────────────────────────────────────────
PLATE_MODEL = "facebook/sam3.1"
PLATE_PROMPT = "black weight plate"
PLATE_SAMPLES = 3                 # stills: first, middle, last
PLATE_MIN_SCORE = 0.5
PLATE_MOVE_TOLERANCE = 0.05       # share of the diameter a still may differ by
PLATE_DIAMETER_M = 0.45           # ASSUMPTION: a standard 450 mm plate
CAMERA_HORIZON = 0.5              # ASSUMPTION: a level camera, horizon mid-frame
ANKLE_HEIGHT_M = 0.08             # ankle joint above the floor, shod

# ── Jumps ────────────────────────────────────────────────────────────────────
KPT_MIN_SCORE = 0.3
SMOOTH_FRAMES = 3                 # running median, frames
JUMP_HIP_SPEED = 1.5              # m/s, horizontal: a takeoff
JUMP_MIN_FRAMES = 4
SEATED_MAX_HIP_M = 0.65           # hips above ankles: bench ~0.45, standing ~0.9
STILL_SECONDS = 0.4               # feet still this long before takeoff
STILL_SPEED = 0.6                 # m/s; ViTPose jitter alone is ~0.3-0.5
TAKEOFF_GAP_SECONDS = 1.0         # still feet end at most this long before takeoff
AIRBORNE_M = 0.06                 # the lower ankle must lift this much
PLANT_SPEED = 0.6                 # m/s: feet planted again
PLANT_FRAMES = 3
FLIGHT_MAX_SECONDS = 1.5
DISTANCE_POINT = "rear_ankle"     # or "mean_ankle"
MIN_JUMP_M = 0.4                  # shorter is a shuffle
TAPE_COLOR = (102, 207, 81)       # BGR, green as the longest jump on the panel
TAPE_SECONDS = 2.5                # tape stays up this long after landing
# The plate is the ruler: tinted and outlined in the SAM demos' blue (#4678D7).
PLATE_MASK_COLOR = (215, 120, 70) # BGR
PLATE_MASK_ALPHA = 0.58
PLATE_EDGE_SHADE = 1.0            # outline = the blue at full strength (the plate is black,
                                  # so the SAM demos' darker 0.6 edge would vanish into the tint)
PLATE_EDGE_PX = 2                 # at 1080 px wide; scales with the export
PLATE_EDGE_ALPHA = 0.6

# ── Highlight reel ───────────────────────────────────────────────────────────
HIGHLIGHTS = True                 # False (or --uncut) keeps the whole clip
HIGHLIGHT_BEFORE_SECONDS = 1.5
HIGHLIGHT_AFTER_SECONDS = 2.0     # at most, past the landing
HIGHLIGHT_EXIT_SECONDS = 0.3      # or this long after the athlete leaves the frame

# ── Bottom panel ─────────────────────────────────────────────────────────────
PANEL_HEADER_SIZE = 52            # px at 1280 px wide; scales with the output
PANEL_FONT = "auto"
PANEL_FONT_INDEX = None
# Credit, bottom-right: ("LABEL", "value") or a plain string.
CREDIT = []
CREDIT_SIZE = 20
CREDIT_FOOTER = 56
CREDIT_SEPARATION = 28
CREDIT_MARGIN = 22
CREDIT_COLOR = (180, 180, 180)
CREDIT_LABEL_COLOR = (120, 120, 120)
OUTPUT_CRF = 20

# ── Output ───────────────────────────────────────────────────────────────────
OUTPUT_DIR = DATA_DIR / "output"
CACHE_DIR = DATA_DIR / "cache"
RUN_STAMP_FORMAT = "%Y%m%d-%H%M%S"
