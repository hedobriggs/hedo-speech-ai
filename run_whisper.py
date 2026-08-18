import whisper
import torch
import warnings

# Disable unneeded background warning messages
warnings.filterwarnings("ignore")

print("⚡ Step 1: Connecting to Mac hardware layers...")
# Bypassing the security pickle check manually for older torch versions
torch.load.__defaults__ = {**torch.load.__defaults__, 'weights_only': False}

print("⚡ Step 2: Loading Whisper engine onto graphics chip (MPS)...")
model = whisper.load_model("base", device="mps")

print("⚡ Step 3: Transcribing audio track...")
audio_path = "/Users/nnamdihedo/Desktop/hedo-speech-ai/play-this-record-male-vocal.wav"
result = model.transcribe(audio_path)

print("\n🤖 --- Whisper AI Transcription Output ---")
print(result["text"].strip())
