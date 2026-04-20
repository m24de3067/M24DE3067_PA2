#!/bin/bash
# =============================================================
# Speech Understanding PA2 - Linux Setup Script
# Supports: Ubuntu 20.04+, Debian 11+, Fedora 36+, Arch Linux
# Run: bash SETUP_LINUX.sh
# =============================================================

set -e

# ── colours ──────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
BLUE='\033[0;34m'; BOLD='\033[1m'; NC='\033[0m'

ok()   { echo -e "  ${GREEN}[OK]  $1${NC}"; }
warn() { echo -e "  ${YELLOW}[!!]  $1${NC}"; }
err()  { echo -e "  ${RED}[XX]  $1${NC}"; }
info() { echo -e "  ${BLUE}[>>]  $1${NC}"; }
hdr()  { echo -e "\n${BOLD}${BLUE}$(printf '=%.0s' {1..60})\n  $1\n$(printf '=%.0s' {1..60})${NC}"; }

hdr "Speech Understanding PA2 - Linux Setup"
echo ""
echo "  Supported distros: Ubuntu, Debian, Fedora, Arch, CentOS/RHEL"
echo "  Estimated time: 10-20 minutes"
echo ""

# ── Detect distro ────────────────────────────────────────────
detect_distro() {
    if [ -f /etc/os-release ]; then
        . /etc/os-release
        echo "$ID"
    elif command -v lsb_release &>/dev/null; then
        lsb_release -is | tr '[:upper:]' '[:lower:]'
    else
        echo "unknown"
    fi
}

DISTRO=$(detect_distro)
info "Detected distro: $DISTRO"

# ── STEP 1: System packages ───────────────────────────────────
hdr "STEP 1/6 - System Packages (ffmpeg, python3, build tools)"

case "$DISTRO" in
    ubuntu|debian|linuxmint|pop)
        info "Using apt (Ubuntu/Debian)..."
        sudo apt-get update -qq
        sudo apt-get install -y \
            python3 python3-pip python3-venv python3-dev \
            ffmpeg \
            build-essential \
            libsndfile1 \
            portaudio19-dev \
            git curl wget \
            --quiet
        ok "System packages installed (apt)"
        ;;

    fedora)
        info "Using dnf (Fedora)..."
        sudo dnf install -y \
            python3 python3-pip python3-virtualenv python3-devel \
            ffmpeg \
            gcc gcc-c++ make \
            libsndfile \
            portaudio-devel \
            git curl wget \
            --quiet
        ok "System packages installed (dnf)"
        ;;

    centos|rhel|rocky|almalinux)
        info "Using dnf/yum (CentOS/RHEL)..."
        sudo dnf install -y epel-release --quiet || sudo yum install -y epel-release --quiet
        sudo dnf install -y \
            python3 python3-pip python3-virtualenv \
            ffmpeg \
            gcc gcc-c++ make \
            libsndfile \
            portaudio-devel \
            git curl wget \
            --quiet || sudo yum install -y python3 python3-pip ffmpeg gcc git --quiet
        ok "System packages installed (dnf/yum)"
        ;;

    arch|manjaro|endeavouros)
        info "Using pacman (Arch)..."
        sudo pacman -Syu --noconfirm \
            python python-pip \
            ffmpeg \
            base-devel \
            libsndfile \
            portaudio \
            git curl wget
        ok "System packages installed (pacman)"
        ;;

    opensuse*|sles)
        info "Using zypper (openSUSE)..."
        sudo zypper install -y \
            python3 python3-pip python3-virtualenv \
            ffmpeg \
            gcc gcc-c++ make \
            libsndfile-devel \
            portaudio-devel \
            git curl wget
        ok "System packages installed (zypper)"
        ;;

    *)
        warn "Unknown distro: $DISTRO"
        warn "Please manually install: python3, python3-pip, ffmpeg, libsndfile, portaudio-devel"
        read -p "  Press Enter to continue anyway..."
        ;;
esac

# ── STEP 2: Verify Python version ────────────────────────────
hdr "STEP 2/6 - Python Version Check"
PYTHON_CMD=""

for cmd in python3.11 python3.10 python3.9 python3; do
    if command -v "$cmd" &>/dev/null; then
        VER=$($cmd --version 2>&1 | awk '{print $2}')
        MAJOR=$(echo $VER | cut -d. -f1)
        MINOR=$(echo $VER | cut -d. -f2)
        if [ "$MAJOR" -eq 3 ] && [ "$MINOR" -ge 9 ]; then
            PYTHON_CMD=$cmd
            ok "Using $cmd (version $VER)"
            break
        fi
    fi
done

if [ -z "$PYTHON_CMD" ]; then
    err "Python 3.9+ not found. Installing Python 3.10..."
    case "$DISTRO" in
        ubuntu|debian)
            sudo apt-get install -y software-properties-common --quiet
            sudo add-apt-repository ppa:deadsnakes/ppa -y
            sudo apt-get update -qq
            sudo apt-get install -y python3.10 python3.10-venv python3.10-dev --quiet
            PYTHON_CMD=python3.10
            ;;
        fedora)
            sudo dnf install -y python3.10 --quiet
            PYTHON_CMD=python3.10
            ;;
        *)
            err "Cannot auto-install Python 3.10 on $DISTRO."
            err "Please install Python 3.9+ manually and re-run."
            exit 1
            ;;
    esac
    ok "Python 3.10 installed"
fi

# ── STEP 3: Verify ffmpeg ────────────────────────────────────
hdr "STEP 3/6 - ffmpeg Check"
if command -v ffmpeg &>/dev/null; then
    FFVER=$(ffmpeg -version 2>&1 | head -1 | awk '{print $3}')
    ok "ffmpeg $FFVER found"
else
    err "ffmpeg not found after install. Trying snap..."
    if command -v snap &>/dev/null; then
        sudo snap install ffmpeg
        ok "ffmpeg installed via snap"
    else
        err "Cannot install ffmpeg. Please install manually:"
        err "  Ubuntu/Debian : sudo apt install ffmpeg"
        err "  Fedora        : sudo dnf install ffmpeg"
        err "  Arch          : sudo pacman -S ffmpeg"
        exit 1
    fi
fi

# ── STEP 4: Virtual environment ──────────────────────────────
hdr "STEP 4/6 - Python Virtual Environment"
if [ -d "pa2_env" ]; then
    ok "pa2_env already exists"
else
    info "Creating virtual environment pa2_env..."
    $PYTHON_CMD -m venv pa2_env
    ok "Virtual environment created"
fi

source pa2_env/bin/activate
info "Upgrading pip..."
pip install --upgrade pip --quiet
ok "Virtual environment ready"

# ── STEP 5: Python packages ───────────────────────────────────
hdr "STEP 5/6 - Python Packages"

# Detect GPU
if command -v nvidia-smi &>/dev/null && nvidia-smi &>/dev/null; then
    info "NVIDIA GPU detected - installing CUDA PyTorch..."
    CUDA_VER=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}' | cut -d. -f1)
    if [ "$CUDA_VER" -ge 12 ] 2>/dev/null; then
        pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121 --quiet
    elif [ "$CUDA_VER" -ge 11 ] 2>/dev/null; then
        pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118 --quiet
    else
        pip install torch torchaudio --quiet
    fi
    ok "PyTorch (CUDA) installed"
else
    info "No GPU detected - installing CPU PyTorch..."
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu --quiet
    ok "PyTorch (CPU) installed"
fi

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

info "Installing optional packages..."
pip install deepfilternet --quiet && ok "deepfilternet installed" || warn "deepfilternet skipped (optional)"
pip install speechbrain   --quiet && ok "speechbrain installed"   || warn "speechbrain skipped (optional)"
pip install crepe         --quiet && ok "crepe installed"         || warn "crepe skipped (optional)"
pip install epitran       --quiet && ok "epitran skipped"         || warn "epitran skipped (optional)"

# ── STEP 6: Create run script ────────────────────────────────
hdr "STEP 6/6 - Creating run scripts"

cat > RUN_PA2.sh << 'EOF'
#!/bin/bash
# Run PA2 pipeline
# Usage: bash RUN_PA2.sh [--skip_download] [--skip_record] [--skip_train]
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source pa2_env/bin/activate
python RUN_ME.py "$@"
EOF
chmod +x RUN_PA2.sh
ok "RUN_PA2.sh created"

# ── DONE ──────────────────────────────────────────────────────
echo ""
echo -e "${BOLD}${GREEN}"
echo "  ╔══════════════════════════════════════════════════╗"
echo "  ║   Linux Setup Complete!                         ║"
echo "  ╚══════════════════════════════════════════════════╝"
echo -e "${NC}"
echo "  Run the full pipeline with:"
echo ""
echo -e "    ${BOLD}bash RUN_PA2.sh${NC}"
echo ""
echo "  Skip flags:"
echo "    bash RUN_PA2.sh --skip_download    # skip YouTube download"
echo "    bash RUN_PA2.sh --skip_record      # skip voice recording"
echo "    bash RUN_PA2.sh --skip_train       # skip LID training"
echo ""
