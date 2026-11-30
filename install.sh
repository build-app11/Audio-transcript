#!/data/data/com.termux/files/usr/bin/bash
# Installer Whisper (whisper.cpp) + Web UI untuk Termux
# Pakai: bash install.sh [model]   contoh: bash install.sh base
set -e

MODEL="${1:-base}"   # tiny | base | small | medium

echo "==> Update paket"
pkg update -y && pkg upgrade -y

echo "==> Install dependensi"
pkg install -y git cmake clang make python ffmpeg wget

echo "==> Install Flask"
pip install flask

echo "==> Download whisper.cpp"
cd "$HOME"
[ -d whisper.cpp ] || git clone https://github.com/ggml-org/whisper.cpp
cd whisper.cpp

echo "==> Compile (bisa 5-15 menit)"
cmake -B build
cmake --build build -j4 --config Release

echo "==> Download model: $MODEL"
bash ./models/download-ggml-model.sh "$MODEL"

echo "==> Siapkan folder web"
mkdir -p "$HOME/whisper-web"
if [ -f "$(dirname "$0")/app.py" ]; then
  cp "$(dirname "$0")/app.py" "$HOME/whisper-web/app.py"
fi

echo
echo "SELESAI. Jalankan web UI dengan:"
echo "  cd ~/whisper-web && python app.py"
echo "Lalu buka http://localhost:5000 di browser HP."
