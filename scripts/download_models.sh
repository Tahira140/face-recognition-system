#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# download_models.sh  –  Fetch all pre-trained Caffe model files
# Usage:  bash scripts/download_models.sh [models_dir]
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

MODELS_DIR="${1:-./models}"
mkdir -p "$MODELS_DIR"

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'

log()  { echo -e "${GREEN}[✓]${NC} $*"; }
warn() { echo -e "${YELLOW}[!]${NC} $*"; }

download() {
    local url="$1" dest="$2"
    if [[ -f "$dest" ]]; then
        warn "Already exists: $(basename "$dest") — skipping."
        return
    fi
    echo "Downloading $(basename "$dest") …"
    curl -L --progress-bar -o "$dest" "$url"
    log "Saved → $dest"
}

BASE_OCV="https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector"
BASE_GH="https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender"

# ── Face Detector (OpenCV SSD ResNet-10) ──────────────────────────────────────
download \
    "$BASE_OCV/deploy.prototxt" \
    "$MODELS_DIR/deploy.prototxt"

download \
    "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel" \
    "$MODELS_DIR/res10_300x300_ssd_iter_140000.caffemodel"

# ── Age ───────────────────────────────────────────────────────────────────────
download \
    "$BASE_GH/age_deploy.prototxt" \
    "$MODELS_DIR/age_deploy.prototxt"

download \
    "https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/static/age_net.caffemodel" \
    "$MODELS_DIR/age_net.caffemodel"

# ── Gender ────────────────────────────────────────────────────────────────────
download \
    "$BASE_GH/gender_deploy.prototxt" \
    "$MODELS_DIR/gender_deploy.prototxt"

download \
    "https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/static/gender_net.caffemodel" \
    "$MODELS_DIR/gender_net.caffemodel"

# ── Emotion (FER-2013 based) ───────────────────────────────────────────────────
# (Add your own emotion model here or use the provided placeholder below)
if [[ ! -f "$MODELS_DIR/emotion_deploy.prototxt" ]]; then
    warn "emotion_deploy.prototxt not found – add your FER model here."
fi

echo ""
log "All models downloaded to: $MODELS_DIR"
