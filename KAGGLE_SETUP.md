# Running VideoGen Studio on Kaggle

Before starting, make sure your Kaggle notebook has:
- **Accelerator:** `GPU T4 x2` or `GPU P100`
- **Internet:** `On` (required for `pip` git installs, `cloudflared`, and HuggingFace model downloads)
- **Important:** Push your local bug fixes (or upload your updated repo) to GitHub first so `git clone` includes the Kaggle fixes in `backend/`.

---

## Cell 1: System Dependencies (`ffmpeg`, `Node.js 20`, `cloudflared`)

```bash
%%bash
set -e

apt-get update -qq
apt-get install -y -qq ffmpeg git curl

# Install Node.js 20 (needed to build the web UI)
if ! command -v node >/dev/null 2>&1 || [ "$(node -v | cut -d. -f1 | tr -d v)" -lt 18 ]; then
  curl -fsSL https://deb.nodesource.com/setup_20.x | bash -
  apt-get install -y -qq nodejs
fi

# Install cloudflared for a free public HTTPS URL (no account needed)
wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared
chmod +x /usr/local/bin/cloudflared

ffmpeg -version | head -n 1
node -v
cloudflared --version
```

---

## Cell 2: Clone Repo & Install Python Dependencies

> **Note:** Installing `backend/requirements.txt` may downgrade NumPy to `<2.0`. If `pip` updates `numpy` or `transformers`, **restart the Kaggle session/kernel** (or run the server in a separate subprocess as shown in Cell 5, which loads the newly installed packages cleanly).

```bash
%%bash
set -e

cd /kaggle/working
if [ ! -d "VideoGen-Studio" ]; then
  git clone https://github.com/Avinash55o/VideoGen-Studio.git
else
  git -C VideoGen-Studio pull --ff-only
fi
cd VideoGen-Studio

pip install -q --upgrade pip
pip install -q -r backend/requirements.txt

# Separate installs required by VideoGen Studio (see justfile / Dockerfile)
pip install -q --no-deps chatterbox-tts
pip install -q --no-deps hume-tada
pip install -q git+https://github.com/QwenLM/Qwen3-TTS.git

# Ensure transformers stays <=4.57.6 (diffusers requires T5EncoderModel from transformers 4.x)
pip install -q "transformers>=4.49.0,<=4.57.6" "diffusers>=0.33.0" sentencepiece
```

---

## Cell 3: Build the Web Frontend

Builds `web/dist` and copies it to `frontend/` so FastAPI serves the React UI directly from the same origin (avoids CORS issues over the tunnel).

```bash
%%bash
set -e

cd /kaggle/working/VideoGen-Studio

# Vite's changelog plugin expects CHANGELOG.md at the repo root
[ -f CHANGELOG.md ] || echo "# Changelog" > CHANGELOG.md

npm ci --silent
npm --prefix web run build

rm -rf frontend
cp -r web/dist frontend
ls -la frontend
```

---

## Cell 4: Verify GPU & Imports

```python
import sys
sys.path.insert(0, "/kaggle/working/VideoGen-Studio")

import torch
import transformers
import diffusers
from transformers import T5EncoderModel
from backend.utils.platform_detect import get_vram_gb, get_cuda_dtype

print("transformers:", transformers.__version__, "| diffusers:", diffusers.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM (GB):", round(get_vram_gb() or 0, 2))
    print("bf16 supported:", torch.cuda.is_bf16_supported())
    print("Selected CUDA dtype:", get_cuda_dtype())
```

---

## Cell 5: Start Server & Expose Public URL

Use `/tmp/hf_cache` for HuggingFace model weights (Kaggle's `/tmp` usually has more scratch space than `/kaggle/working`'s 20 GB limit) and `/kaggle/working/videogen_data` for your SQLite DB, clips, and renders.

```python
import os
import re
import subprocess
import time

REPO_DIR = "/kaggle/working/VideoGen-Studio"
DATA_DIR = "/kaggle/working/videogen_data"
MODELS_DIR = "/tmp/hf_cache"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

env = os.environ.copy()
env["VIDEOGEN_MODELS_DIR"] = MODELS_DIR
env["HF_HUB_CACHE"] = MODELS_DIR
env["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"
env["HF_HUB_DISABLE_XET"] = "1"
env["NUMBA_CACHE_DIR"] = "/tmp/numba_cache"
env["PYTHONUNBUFFERED"] = "1"

# Start FastAPI server in background
server_log = open("/tmp/videogen_server.log", "w")
server_proc = subprocess.Popen(
    [
        "python3", "-m", "backend.main",
        "--host", "0.0.0.0",
        "--port", "17493",
        "--data-dir", DATA_DIR,
    ],
    cwd=REPO_DIR,
    env=env,
    stdout=server_log,
    stderr=subprocess.STDOUT,
)

# Wait for server health endpoint
import urllib.request
for _ in range(60):
    try:
        with urllib.request.urlopen("http://127.0.0.1:17493/health", timeout=2) as resp:
            if resp.status == 200:
                print("Server is up:", resp.read().decode())
                break
    except Exception:
        time.sleep(2)
else:
    print("Server failed to start. Last logs:")
    with open("/tmp/videogen_server.log") as f:
        print(f.read()[-3000:])
    raise RuntimeError("VideoGen Studio server did not become healthy")

# Start Cloudflare Tunnel
tunnel_proc = subprocess.Popen(
    ["cloudflared", "tunnel", "--url", "http://127.0.0.1:17493"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)

public_url = None
for line in tunnel_proc.stdout:
    match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
    if match:
        public_url = match.group(0)
        print("\nOpen VideoGen Studio UI here:", public_url)
        break
```

---

## Cell 6 (Optional): Check Logs or Stop Server

```python
# Print recent server logs
with open("/tmp/videogen_server.log") as f:
    print(f.read()[-4000:])
```

```python
# Stop server and tunnel when finished
server_proc.terminate()
tunnel_proc.terminate()
print("Stopped server and tunnel.")
```

---

## Recommended Models for Kaggle (16 GB VRAM / 30 GB RAM)

Stick to models that fit within Kaggle's T4/P100 memory and disk limits:
- **Video:** `wan-t2v-1.3b` (Wan2.1 T2V 1.3B), `cogvideo-2b-t2v` (CogVideoX 2B), `ltx-video`, `svd-xt`
- **TTS / Voice:** `kokoro`, `luxtts`, `qwen-tts-0.6B`, `qwen-tts-1.7B`, `chatterbox-tts`
- **STT / LLM:** Whisper (`base`, `small`, `turbo`), Qwen3 (`0.6B`, `1.7B`)

Avoid `wan-i2v-14b` (~28 GB), `hunyuan-video` (~24 GB), and `mochi-1-preview` (~19 GB) on free Kaggle GPUs—they will exceed disk/RAM/VRAM limits.
