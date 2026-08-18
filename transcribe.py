#!/usr/bin/env python3
import argparse
import os
import sys

import torch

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
