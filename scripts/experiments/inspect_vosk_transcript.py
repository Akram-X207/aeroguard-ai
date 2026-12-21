import json
import librosa
import numpy as np
from vosk import Model, KaldiRecognizer

audio_path = r"test_audio\normal\ESC50_3-150231-A-21.wav"
model_path = r"models\vosk-model-small-en-us-0.15"

print("Loading recording...")
audio, sr = librosa.load(audio_path, sr=16000, mono=True)

audio = np.asarray(audio, dtype=np.float32)
audio_int16 = np.clip(audio * 32767, -32768, 32767).astype(np.int16)

print("Loading Vosk model...")
model = Model(model_path)

recognizer = KaldiRecognizer(model, 16000)
recognizer.SetWords(True)

recognizer.AcceptWaveform(audio_int16.tobytes())

result = json.loads(recognizer.FinalResult())

print("\n========== VOSK RAW RESULT ==========")
print(json.dumps(result, indent=4))

print("\n========== SUMMARY ==========")
print("Recognized text:", result.get("text", ""))
print("Audio duration:", round(len(audio) / sr, 2), "seconds")
