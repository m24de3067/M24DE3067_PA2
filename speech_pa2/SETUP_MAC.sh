#!/bin/bash
# =============================================================
# Speech Understanding PA2 - macOS Setup Script
# Run: bash SETUP_MAC.sh
# =============================================================

set -e   # exit on first error

# ── colours ──────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
BLUE='\033[0;34m'; BOLD='\033[1m'; NC='\033[0m'

ok()   { echo -e "  ${GREEN}[OK]  $1${NC}"; }
warn() { echo -e "  ${YELLOW}[!!]  $1${NC}"; }
err()  { echo -e "  ${RED}[XX]  $1${NC}"; }
info() { echo -e "  ${BLUE}[>>]  $1${NC}"; }
hdr()  { echo -e "\n${BOLD}${BLUE}$(printf '=%.0s' {1..60})\n  $1\n$(printf '=%.0s' {1..60})${NC}"; }

hdr "Speech Understanding PA2 - macOS Setup"
echo ""
echo "  This script will install everything needed to run PA2."
echo "  Estimated time: 10-20 minutes (first run)"
echo ""

# ── STEP 1: Xcode Command Line Tools ─────────────────────────
hdr "STEP 1/7 - Xcode Command Line Tools"
if xcode-select -p &>/dev/null; then
    ok "Xcode CLI tools already installed"
else
    info "Installing Xcode Command Line Tools..."
    info "A dialog will appear - click Install and wait for it to finish."
    xcode-select --install
    echo ""
    read -p "  Press Enter after Xcode tools finish installing..."
fi

# ── STEP 2: Homebrew ─────────────────────────────────────────
hdr "STEP 2/7 - Homebrew Package Manager"
if command -v brew &>/dev/null; then
    ok "Homebrew already installed"
    info "Updating Homebrew..."
    brew update --quiet
else
    info "Installing Homebrew..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

    # Add brew to PATH for Apple Silicon Macs
    if [[ $(uname -m) == "arm64" ]]; then
        info "Apple Silicon detected - adding Homebrew to PATH..."
        echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> ~/.zprofile
        eval "$(/opt/homebrew/bin/brew shellenv)"
    fi
    ok "Homebrew installed"
fi

# ── STEP 3: Python 3.10 ──────────────────────────────────────
hdr "STEP 3/7 - Python 3.10"
PYTHON_CMD=""

# Check for suitable python version
for cmd in python3.11 python3.10 python3; do
    if command -v "$cmd" &>/dev/null; then
        VER=$($cmd --version 2>&1 | awk '{print $2}')
        MAJOR=$(echo $VER | cut -d. -f1)
        MINOR=$(echo $VER | cut -d. -f2)
        if [ "$MAJOR" -eq 3 ] && [ "$MINOR" -ge 9 ]; then
            PYTHON_CMD=$cmd
            ok "Found $cmd ($VER)"
            break
        fi
    fi
done

if [ -z "$PYTHON_CMD" ]; then
    info "Installing Python 3.10 via Homebrew..."
    brew install python@3.10
    PYTHON_CMD=python3.10
    ok "Python 3.10 installed"
fi

# ── STEP 4: ffmpeg ───────────────────────────────────────────
hdr "STEP 4/7 - ffmpeg"
if command -v ffmpeg &>/dev/null; then
    ok "ffmpeg already installed: $(ffmpeg -version 2>&1 | head -1)"
else
    info "Installing ffmpeg via Homebrew..."
    brew install ffmpeg
    ok "ffmpeg installed"
fi

# ── STEP 5: Virtual environment ──────────────────────────────
hdr "STEP 5/7 - Python Virtual Environment"
if [ -d "pa2_env" ]; then
    ok "pa2_env already exists"
else
    info "Creating virtual environment pa2_env..."
    $PYTHON_CMD -m venv pa2_env
    ok "Virtual environment created"
fi

# Activate
source pa2_env/bin/activate
ok "Virtual environment activated"

# Upgrade pip
info "Upgrading pip..."
pip install --upgrade pip --quiet

# ── STEP 6: Python packages ───────────────────────────────────
hdr "STEP 6/7 - Python Packages"

# Detect Apple Silicon for correct PyTorch install
ARCH=$(uname -m)
if [ "$ARCH" == "arm64" ]; then
    info "Apple Silicon (M1/M2/M3) detected - installing MPS-enabled PyTorch..."
    pip install torch torchaudio --quiet
else
    info "Intel Mac detected - installing PyTorch..."
    pip install torch torchaudio --quiet
fi
ok "PyTorch installed"

info "Installing core packages..."
pip install \
    "transformers>=4.40.0" \
    accelerate \
    numpy scipy \
    jiwer \
    soundfile \
    scikit-learn \
    librosa \
    reportlab \
    yt-dlp \
    sounddevice \
    --quiet
ok "Core packages installed"

info "Installing optional packages (some may fail - that is OK)..."
pip install deepfilternet --quiet  && ok "deepfilternet installed" || warn "deepfilternet skipped (optional)"
pip install speechbrain   --quiet  && ok "speechbrain installed"   || warn "speechbrain skipped (optional)"
pip install crepe         --quiet  && ok "crepe installed"         || warn "crepe skipped (optional)"
pip install epitran       --quiet  && ok "epitran skipped (optional)" || warn "epitran skipped (optional)"

# ── STEP 7: Create run script ────────────────────────────────
hdr "STEP 7/7 - Creating run scripts"

# RUN_PA2.sh
cat > RUN_PA2.sh << 'EOF'
#!/bin/bash
# Run PA2 pipeline - double-click or: bash RUN_PA2.sh
source pa2_env/bin/activate
python RUN_ME.py "$@"
EOF
chmod +x RUN_PA2.sh
ok "RUN_PA2.sh created"

# yt-dlp check
if ! command -v yt-dlp &>/dev/null; then
    info "Installing yt-dlp globally..."
    pip install yt-dlp --quiet
fi
ok "yt-dlp ready"

# ── DONE ──────────────────────────────────────────────────────
echo ""
echo -e "${BOLD}${GREEN}"
echo "  ╔══════════════════════════════════════════════════╗"
echo "  ║   macOS Setup Complete!                         ║"
echo "  ╚══════════════════════════════════════════════════╝"
echo -e "${NC}"
echo "  Next step - run the full pipeline:"
echo ""
echo -e "    ${BOLD}bash RUN_PA2.sh${NC}"
echo ""
echo "  Or with skip flags (if you already have some files):"
echo "    bash RUN_PA2.sh --skip_download    # already have original_segment.wav"
echo "    bash RUN_PA2.sh --skip_record      # already have student_voice_ref.wav"
echo "    bash RUN_PA2.sh --skip_train       # already have checkpoints/lid_model.pt"
echo ""
