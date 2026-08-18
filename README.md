---

Local Speech-to-Text with Whisper (Mac Setup Guide)
A simple, offline speech-to-text pipeline using OpenAI's Whisper model, running entirely on your Mac - no internet required after setup, no data leaving your machine.
This guide walks through deploying an offline speech-to-text pipeline using OpenAI's Whisper model, running entirely on your Mac. The set up comprosed setting the environment, installing dependencies, fixing the common errors you'll hit along the way, and building a reusable script you can run anytime.
What You'll Have by the End
A command you can run like this, anytime, on any audio file:
python3 transcribe.py "/path/to/your/audio.wav"
And it'll print out the transcribed text - completely offline, using AI running locally on your Mac.
Step 1: Create a Project Folder
Keep things organized in one place.
mkdir ~/Desktop/hedo-speech-ai
cd ~/Desktop/hedo-speech-ai
Step 2: Create a Virtual Environment
A virtual environment keeps this project's Python packages separate from everything else on your system - so nothing conflicts with other projects.
python3 -m venv speech_env
source speech_env/bin/activate
Once activated, you'll see (speech_env) at the start of your terminal prompt. That means you're working inside the isolated environment.
Step 3: Install the Required Tools
Whisper itself:
pip install openai-whisper
ffmpeg (Whisper needs this to read audio files):
brew install ffmpeg
(If you don't have Homebrew installed, get it first from brew.sh)
Torch (the AI engine underneath Whisper):
There's a known compatibility issue where newer versions of PyTorch (2.6+) block Whisper's model files from loading properly, due to a stricter security setting. To avoid this entirely, install a version just below that threshold:
pip install "torch==2.2.2"
Step 4: Understand the Two Errors You'll Likely Hit (and Why)
If you skip straight to running Whisper, you'll probably run into one of these. Here's what's actually happening, so it's not a mystery:
Error 1: weights_only UnpicklingError
Newer PyTorch versions default to a stricter, safer way of loading model files. Whisper's checkpoint files aren't fully compatible with that stricter mode yet, so loading fails unless we explicitly tell PyTorch to relax that setting.
Error 2: Invalid buffer size on MPS (Apple GPU)
Macs with Apple Silicon can run AI models on the GPU via something called "MPS." There's a bug in this version of PyTorch where loading Whisper's model directly onto the GPU corrupts part of the data during transfer. Running on the CPU instead avoids this bug entirely - and for a model this size, you won't notice much speed difference.
Both of these are handled automatically in the script below, so you won't need to think about them again.
Step 5: Create the Transcription Script
Open a new file using vi:
vi transcribe.py
Press i to enter insert mode, then paste this in:
#!/usr/bin/env python3
import argparse
import os
import sys
import torch

# Relaxes PyTorch's strict loading mode so Whisper's model files load correctly
_original_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _original_load(*args, **kwargs)
torch.load = _patched_load
import whisper

def transcribe(audio_path: str, model_name: str = "base", device: str = "cpu", save: bool = False):
    if not os.path.exists(audio_path):
        print(f"❌ File not found: {audio_path}")
        sys.exit(1)
    print(f"🔄 Loading Whisper model '{model_name}' on {device}...")
    model = whisper.load_model(model_name, device=device)
    print("🎙️  Transcribing... (this may take a moment)")
    result = model.transcribe(audio_path)
    text = result["text"].strip()
    print("\n🤖 --- Transcription ---")
    print(text)
    if save:
        out_path = os.path.splitext(audio_path)[0] + ".txt"
        with open(out_path, "w") as f:
            f.write(text)
        print(f"\n💾 Saved to: {out_path}")
    return text

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transcribe an audio file using local Whisper.")
    parser.add_argument("audio_path", help="Path to the audio file (.wav, .mp3, etc.)")
    parser.add_argument("--model", default="base", help="Whisper model size: tiny, base, small, medium, large (default: base)")
    parser.add_argument("--device", default="cpu", help="Device to run on: cpu or mps")
    parser.add_argument("--save", action="store_true", help="Save the transcription to a .txt file")
    args = parser.parse_args()
    transcribe(args.audio_path, model_name=args.model, device=args.device, save=args.save)
Save and exit:
Press Esc
Type :wq
Press Enter

---

Step 6: Run It
Basic transcription - just prints the text to your terminal:
python3 transcribe.py "/Users/nnamdihedo/Downloads/your-audio.wav"
Save the result to a .txt file automatically, right next to the audio file:
python3 transcribe.py "/Users/nnamdihedo/Downloads/your-audio.wav" --save
Use a bigger, more accurate model (slower, but better quality):
python3 transcribe.py "/Users/nnamdihedo/Downloads/your-audio.wav" --model small

---

Model Size Cheat Sheet
Model Speed Accuracy Best For tiny Fastest Lowest Quick drafts, low-stakes notes base Fast Good Everyday use (default) small Moderate Better Interviews, important recordings medium Slow High Professional transcription large Slowest Best Maximum accuracy, no time pressure

---

Optional: Run It From Anywhere
Instead of cd-ing into the project folder every time, add a shortcut to your shell config:
echo 'alias transcribe="source ~/Desktop/hedo-speech-ai/speech_env/bin/activate && python3 ~/Desktop/hedo-speech-ai/transcribe.py"' >> ~/.zshrc
source ~/.zshrc
Now, from any terminal window, you can simply run:
transcribe "/path/to/any/audio.wav"

---

Quick Reference: Every Time You Start a New Session
Since the virtual environment doesn't stay active between terminal sessions, you'll need to reactivate it each time you open a new terminal:
cd ~/Desktop/hedo-speech-ai
source speech_env/bin/activate
Then you're ready to transcribe.
Summary
You now have a fully offline, private speech-to-text tool running locally on your Mac. No API keys, no per-minute costs, no audio leaving your device - just Whisper doing the work locally, with all the known compatibility issues already handled for you.
