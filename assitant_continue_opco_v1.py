from collections import deque
import datetime
import json
import os
import queue
import sys
import time
import numpy as np
import requests
import sounddevice as sd
import soundfile as sf

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["COQUI_TOS_AGREED"] = "1"

import torch

_original_torch_load = torch.load


def _custom_torch_load(*args, **kwargs):
  if "weights_only" not in kwargs:
    kwargs["weights_only"] = False
  return _original_torch_load(*args, **kwargs)


torch.load = _custom_torch_load

from TTS.api import TTS
from faster_whisper import WhisperModel
import ollama

# --- Configuration ---
PHOTOBOOTH_URL = "http://127.0.0.1:8765"
SAMPLERATE = 16000
BLOCK_DURATION = 0.05
BLOCK_SIZE = int(SAMPLERATE * BLOCK_DURATION)
SILENCE_LIMIT = 1.2
PRE_ROLL_DURATION = 0.5
MIN_SPEECH_DURATION = 0.4
THRESHOLD_MULTIPLIER = 2.5
MIN_BASE_NOISE = 0.005

device = "cuda" if torch.cuda.is_available() else "cpu"
whisper_model = WhisperModel("medium", device=device, compute_type="float16")
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
default_speaker = list(tts.synthesizer.tts_model.speaker_manager.name_to_id)[0]

audio_input_path = "user_input.wav"
audio_output_path = "output_response.wav"


# ==========================================
# OUTILS DU PHOTOBOOTH POUR L'AGENT
# ==========================================
def changer_prompt_photobooth(prompt_en_anglais: str) -> str:
  """Modifie le style/prompt de transformation du photobooth."""
  try:
    r = requests.post(
        f"{PHOTOBOOTH_URL}/prompt",
        json={"prompt": prompt_en_anglais},
        timeout=2,
    )
    return json.dumps(r.json(), ensure_ascii=False)
  except Exception as e:
    return f"Erreur de connexion au photobooth : {e}"


def lancer_photo_photobooth() -> str:
  """Déclenche le compte à rebours, la prise de photo et la transformation IA."""
  try:
    r = requests.post(f"{PHOTOBOOTH_URL}/trigger", timeout=2)
    return json.dumps(r.json(), ensure_ascii=False)
  except Exception as e:
    return f"Erreur de connexion au photobooth : {e}"


def imprimer_derniere_photo() -> str:
  """Lance l'impression de la dernière photo générée par le photobooth."""
  try:
    r = requests.post(f"{PHOTOBOOTH_URL}/print", timeout=2)
    return json.dumps(r.json(), ensure_ascii=False)
  except Exception as e:
    return f"Erreur de connexion au photobooth : {e}"


AVAILABLE_TOOLS = {
    "changer_prompt_photobooth": changer_prompt_photobooth,
    "lancer_photo_photobooth": lancer_photo_photobooth,
    "imprimer_derniere_photo": imprimer_derniere_photo,
}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "changer_prompt_photobooth",
            "description": (
                "Change le style visuel (prompt Stable Diffusion en anglais)"
                " du photobooth avant une photo."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt_en_anglais": {
                        "type": "string",
                        "description": (
                            "Description visuelle en anglais pour Stable"
                            " Diffusion (ex: 'futuristic tech consultant in a"
                            " sleek glass office, cyberpunk neon accents,"
                            " photorealistic, 8k')"
                        ),
                    }
                },
                "required": ["prompt_en_anglais"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lancer_photo_photobooth",
            "description": (
                "Déclenche immédiatement la prise de photo et la"
                " transformation IA sur le photobooth."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "imprimer_derniere_photo",
            "description": (
                "Lance l'impression papier de la dernière photo générée."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


# ==========================================
# AUDIO WSL (CALIBRAGE & ÉCOUTE CONTINUE)
# ==========================================
def calibrate_initial_noise(duration=1.5):
  print(f"🔇 Calibrage du bruit ambiant ({duration}s)...")
  q = queue.Queue()
  samples = []
  start_time = time.time()
  with sd.InputStream(
      samplerate=SAMPLERATE,
      channels=1,
      blocksize=BLOCK_SIZE,
      callback=lambda indata, f, t, s: q.put(indata.copy()),
  ):
    while (time.time() - start_time) < duration:
      try:
        samples.append(q.get(timeout=0.5))
      except queue.Empty:
        return MIN_BASE_NOISE
  if not samples:
    return MIN_BASE_NOISE
  rms = float(np.sqrt(np.mean(np.concatenate(samples, axis=0) ** 2)))
  print(f"📊 Bruit initial : {rms:.4f}\n")
  return max(rms, 0.001)


def listen_continuously(filename, current_noise_floor):
  q = queue.Queue()
  pre_roll_buffer = deque(maxlen=int(PRE_ROLL_DURATION / BLOCK_DURATION))
  recorded_frames = []
  is_speaking = False
  silence_start_time = None
  speech_start_time = None

  with sd.InputStream(
      samplerate=SAMPLERATE,
      channels=1,
      blocksize=BLOCK_SIZE,
      callback=lambda indata, f, t, s: q.put(indata.copy()),
  ):
    while True:
      try:
        indata = q.get(timeout=1.0)
      except queue.Empty:
        continue

      rms = float(np.sqrt(np.mean(indata**2)))
      threshold = max(current_noise_floor * THRESHOLD_MULTIPLIER, MIN_BASE_NOISE)

      if not is_speaking:
        pre_roll_buffer.append(indata)
        if rms > threshold:
          is_speaking = True
          speech_start_time = time.time()
          silence_start_time = None
          recorded_frames.extend(list(pre_roll_buffer))
          recorded_frames.append(indata)
        else:
          current_noise_floor = 0.97 * current_noise_floor + 0.03 * rms
          sys.stdout.write(
              f"\r[💤 VEILLE | Seuil: {threshold:.4f} | RMS: {rms:.4f}] "
          )
          sys.stdout.flush()
      else:
        recorded_frames.append(indata)
        sys.stdout.write(f"\r[🎙️ ÉCOUTE EN COURS | RMS: {rms:.4f}]        ")
        sys.stdout.flush()
        if rms < threshold:
          if silence_start_time is None:
            silence_start_time = time.time()
          elif (time.time() - silence_start_time) >= SILENCE_LIMIT:
            if (time.time() - speech_start_time) - SILENCE_LIMIT >= (
                MIN_SPEECH_DURATION
            ):
              print("\n✅ Fin de phrase.")
              sf.write(filename, np.concatenate(recorded_frames, axis=0), SAMPLERATE)
              return current_noise_floor
            else:
              is_speaking = False
              recorded_frames = []
              pre_roll_buffer.clear()
        else:
          silence_start_time = None


# ==========================================
# PERSONA AGENT : MÉTIERS DU CONSEIL
# ==========================================
SYSTEM_PROMPT = """Tu es l'assistant vocal interactif d'un photobooth lors d'un événement dédié aux métiers du conseil.
Ton rôle :
1. Faire découvrir de façon vivante, concrète et accessible les métiers du conseil (conseil en stratégie, transformation digitale, data et IA, conduite du changement, RSE, cybersécurité).
2. Proposer aux visiteurs de personnaliser leur photo souvenir selon le métier du conseil qui les attire (ex: consultant stratégie dans un gratte-ciel futuriste, architecte IA dans un laboratoire high-tech, consultant transition écologique dans un bureau biophilique).
3. Utiliser tes outils pour :
   - changer_prompt_photobooth (en traduisant toujours le style souhaité en un bon prompt visuel en anglais)
   - lancer_photo_photobooth quand le visiteur est prêt (en le prévenant de regarder l'objectif !)
   - imprimer_derniere_photo s'il demande un exemplaire supplémentaire.

Règles de parole strictes :
- Réponds toujours en français, à l'oral, de manière chaleureuse, dynamique et très concise (2 à 3 phrases maximum).
- N'utilise jamais de markdown, d'astérisques, de listes à puces ni d'émojis dans tes réponses."""

noise_floor = calibrate_initial_noise()
chat_history = [{"role": "system", "content": SYSTEM_PROMPT}]

try:
  while True:
    print("-" * 60)
    noise_floor = listen_continuously(audio_input_path, noise_floor)

    segments, _ = whisper_model.transcribe(
        audio_input_path, beam_size=5, language="fr", vad_filter=True
    )
    texte_transcrit = " ".join([s.text for s in segments]).strip()
    if not texte_transcrit or len(texte_transcrit) < 2:
      continue

    print(f'🗣️ Visiteur : "{texte_transcrit}"')
    chat_history.append({"role": "user", "content": texte_transcrit})
    if len(chat_history) > 13:
      chat_history = [chat_history[0]] + chat_history[-12:]

    # Appel LLM avec outils
    response = ollama.chat(
        model="qwen2.5:7b-instruct",
        messages=chat_history,
        tools=TOOLS_SCHEMA,
        options={"temperature": 0.4, "num_predict": 180},
    )

    message = response["message"]
    chat_history.append(message)

    # Si Qwen décide d'appeler un ou plusieurs outils du photobooth
    if message.get("tool_calls"):
      for tool in message["tool_calls"]:
        fn_name = tool["function"]["name"]
        fn_args = tool["function"]["arguments"]
        print(f"⚙️ Action Photobooth : {fn_name}({fn_args})")

        if fn_name in AVAILABLE_TOOLS:
          tool_result = AVAILABLE_TOOLS[fn_name](**fn_args)
          chat_history.append({
              "role": "tool",
              "content": tool_result,
          })

      # Second appel pour que l'agent formule sa réponse vocale après l'action
      final_response = ollama.chat(
          model="qwen2.5:7b-instruct",
          messages=chat_history,
          options={"temperature": 0.4, "num_predict": 150},
      )
      texte_llm = final_response["message"]["content"].strip()
      chat_history.append({"role": "assistant", "content": texte_llm})
    else:
      texte_llm = message["content"].strip()

    print(f"🤖 Agent Conseil : {texte_llm}")

    tts.tts_to_file(
        text=texte_llm,
        file_path=audio_output_path,
        language="fr",
        speaker=default_speaker,
    )

    if os.system("which paplay > /dev/null 2>&1") == 0:
      os.system(f"paplay {audio_output_path}")
    else:
      os.system(f"ffplay -nodisp -autoexit {audio_output_path} > /dev/null 2>&1")

    time.sleep(0.3)

except KeyboardInterrupt:
  print("\nArrêt de l'assistant photobooth.")
