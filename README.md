# MoM Generator

The local FastAPI app uses the same pipeline as `mom-generator-final.ipynb`. It transcribes with Faster-Whisper `base` on the CPU and uses Ollama `qwen2.5:1.5b` for meeting analysis.

## Setup

FFmpeg, ffprobe, and Ollama must be installed. From a terminal with Conda available, run these commands once as needed.

```bash
cd /home/dushyant/Projects/mom-generator
conda activate ai
python -m pip install -r requirements.txt
ollama pull qwen2.5:1.5b
python -c "from faster_whisper.utils import download_model; download_model('base')"
```

If Ollama is not already running on port 11434, run `ollama serve` in a separate terminal. Pulling the models is a one-time setup step. Web runs use the cached Whisper model and local Ollama.

## Start or restart

```bash
cd /home/dushyant/Projects/mom-generator
conda run --no-capture-output -n ai python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [http://localhost:8000](http://localhost:8000), select `test_5min.wav` or another recording, and click **Generate Minutes**. Each upload writes its 12 files to `runs/<run-id>/outputs/`. Keep the server running until processing finishes. Stop it with Ctrl+C before restarting.

The notebook still runs its original stage sequence and writes to `outputs/` by default. Settings and stage controls are in `mom_pipeline.py`.
