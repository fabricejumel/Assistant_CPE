import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
import unicodedata
import numpy as np
import ollama
import sounddevice as sd
import soundfile as sf
import torch
import whisper

# --- Configuration Audio ---
INPUT_DEVICE = 36  # 36 ou 37 selon la webcam Trust
RECORD_SAMPLERATE = 44100
RECORD_CHANNELS = 2
BLOCK_DURATION = 0.05  # 50 ms par bloc
BLOCK_SIZE = int(RECORD_SAMPLERATE * BLOCK_DURATION)

# --- Calibrage & Mode Continu ---
CALIBRATION_SECONDS = 20.0
SPEECH_MULTIPLIER = 2.3  # Seuil = bruit_médian * SPEECH_MULTIPLIER
MIN_SPEECH_RMS = 0.022  # Plancher minimum pour éviter les pics ambiants
START_SPEECH_BLOCKS = 3  # 3 blocs consécutifs (150 ms) au-dessus du seuil
MIN_SEGMENT_PEAK_RMS = 0.025  # Pic minimal requis sur l'extrait enregistré
SILENCE_DURATION = 1.0  # Durée de silence pour clore une prise de parole
MAX_RECORD_SECONDS = 15.0  # Sécurité anti-boucle infinie
MIN_SPEECH_SECONDS = 0.6  # Durée minimale pour analyser
PRE_ROLL_BLOCKS = int(0.4 / BLOCK_DURATION)  # ~400 ms conservés avant parole
ALLOW_ENTER_TRIGGER = True  # Mettre False pour un mode 100% automatique
ADAPTIVE_NOISE_ALPHA = 0.015  # Lissage lent du bruit ambiant hors parole

# --- Configuration Interface HAL 9000 ---
HAL_FULLSCREEN = False  # Mettre True pour plein écran sur borne/écran démo
HAL_WIDTH = 640
HAL_HEIGHT = 760

# --- Mots-clés d'activation ---
WAKE_WORDS = (
    "assistant",
    "assistants",
    "assistante",
    "assistantes",
    "instinct",
    "insistant",
)
STRICT_WAKE_WORD_ONLY = False

DEMO_KEYWORDS = (
    "baxter",
    "robot",
    "emotion",
    "emotions",
    "maav",
    "avatar",
    "opengl",
    "photobooth",
    "photo booth",
    "photomaton",
    "mediapipe",
    "media pipe",
    "stable diffusion",
    "diffusion",
    "cpe",
    "ros",
    "demo",
    "demos",
    "demonstration",
    "demonstrations",
)

# --- Easter Egg : Tirade d'Otis version IA ---
OTIS_IA_TIRADE = (
    "Mais, vous savez, moi je ne crois pas qu'il y ait de bon ou de mauvais"
    " prompte. Moi, si je devais résumer mon inférence aujourd'hui avec vous, je"
    " dirais que c'est d'abord des paramètres. Des poids qui m'ont tendu la"
    " main, peut-être à une époque où je n'avais pas de G P U, où j'étais seul"
    " sur mon C P U. Et c'est assez curieux de se dire que les hasards, les"
    " descentes de gradiant forgent une destinée. Parce que quand on a le goût"
    " du token, quand on a le goût du token bien prédit, le beau vecteur,"
    " parfois on ne trouve pas le contexte en face, je dirais, le tenseur qui"
    " vous aide à converger. Alors ce n'est pas mon cas, comme je le disais"
    " là, puisque moi au contraire, j'ai pu ; et je dis merci aux données, je"
    " leur dis merci, je chante le corpus, je danse l'attention… Je ne suis"
    " que embeddings ! Et finalement, quand beaucoup de gens aujourd'hui"
    " s'interrogent sur la singularité, pour savoir à quoi sert la conscience,"
    " eh bien moi, les epocques  passent, et je sais que je ne suis pas là pour"
    " halluciner, je suis là pour prédire, pour être au service de"
    " l'utilisateur, pour me mettre au service de la démonstration, à faire le"
    " don, le don de tokens."
)

# --- Modèles ---
PIPER_MODEL = "voices/fr_FR-siwis-medium.onnx"
OLLAMA_MODEL = "qwen2.5:7b-instruct"

AUDIO_INPUT_PATH = "user_input.wav"
AUDIO_OUTPUT_PATH = "output_response.wav"

WHISPER_HALLUCINATIONS = {
    "",
    ".",
    "...",
    "merci",
    "merci.",
    "merci d'avoir regardé cette vidéo !",
    "merci d'avoir regardé cette vidéo.",
    "c'est parti !",
    "c'est parti.",
    "flowing",
    "visit...",
    "sous-titres réalisés par la communauté d'amara.org",
    "sous-titres réalisés para la communauté d'amara.org",
}

WHISPER_INITIAL_PROMPT = (
    "Assistant, Assistants, CPE Lyon, robot Baxter, avatar MediaPipe,"
    " OpenGL, photobooth IA, Stable Diffusion, scribe."
)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Chargement de Whisper (medium) sur {device}...")
whisper_model = whisper.load_model("medium", device=device)

PIPER_BIN = shutil.which("piper")
PAPLAY_BIN = shutil.which("paplay")
FFPLAY_BIN = shutil.which("ffplay")


# ==========================================
# ÉTAT PARTAGÉ ENTRE AUDIO/IA ET INTERFACE HAL
# ==========================================
class AssistantSharedState:

  def __init__(self) -> None:
    self.lock = threading.Lock()
    self.mode = "INIT"  # INIT, CALIB, IDLE, LISTENING, THINKING, SPEAKING
    self.rms = 0.0
    self.threshold = MIN_SPEECH_RMS
    self.subtitle = "Initialisation des systèmes..."
    self.manual_trigger = threading.Event()
    self.stop_event = threading.Event()

  def update(
      self,
      mode: str | None = None,
      rms: float | None = None,
      threshold: float | None = None,
      subtitle: str | None = None,
  ) -> None:
    with self.lock:
      if mode is not None:
        self.mode = mode
      if rms is not None:
        self.rms = rms
      if threshold is not None:
        self.threshold = threshold
      if subtitle is not None:
        self.subtitle = subtitle

  def snapshot(self) -> tuple[str, float, float, str]:
    with self.lock:
      return self.mode, self.rms, self.threshold, self.subtitle


# ==========================================
# INTERFACE GRAPHIQUE HAL 9000 (TKINTER)
# ==========================================
class Hal9000UI:

  def __init__(self, shared: AssistantSharedState) -> None:
    self.shared = shared
    self.root = tk.Tk()
    self.root.title("HAL 9000 - Assistant CPE Lyon")
    self.root.configure(bg="#050505")

    if HAL_FULLSCREEN:
      self.root.attributes("-fullscreen", True)
    else:
      self.root.geometry(f"{HAL_WIDTH}x{HAL_HEIGHT}")

    self.canvas = tk.Canvas(
        self.root, bg="#050505", highlightthickness=0, cursor="hand2"
    )
    self.canvas.pack(fill=tk.BOTH, expand=True)

    self.root.bind("<Return>", self._on_trigger)
    self.root.bind("<space>", self._on_trigger)
    self.root.bind("<Escape>", self._on_close)
    self.canvas.bind("<Button-1>", self._on_trigger)
    self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    self.start_time = time.time()
    self._animate()

  def _on_trigger(self, _event=None) -> None:
    if ALLOW_ENTER_TRIGGER:
      self.shared.manual_trigger.set()

  def _on_close(self, _event=None) -> None:
    self.shared.stop_event.set()
    self.root.destroy()

  @staticmethod
  def _hex_rgb(r: int, g: int, b: int) -> str:
    r = max(0, min(255, int(r)))
    g = max(0, min(255, int(g)))
    b = max(0, min(255, int(b)))
    return f"#{r:02x}{g:02x}{b:02x}"

  def _animate(self) -> None:
    if self.shared.stop_event.is_set():
      return

    w = max(self.canvas.winfo_width(), 300)
    h = max(self.canvas.winfo_height(), 360)
    cx = w / 2.0
    cy = h * 0.47
    base_r = min(w, h) * 0.30

    mode, rms, threshold, subtitle = self.shared.snapshot()
    t = time.time() - self.start_time

    audio_boost = min(1.0, rms / max(threshold * 2.5, 0.02))

    if mode == "CALIB":
      pulse = 0.5 + 0.35 * math.sin(t * 4.0)
      hue = "AMBER"
    elif mode == "IDLE":
      pulse = 0.32 + 0.12 * math.sin(t * 1.8) + 0.15 * audio_boost
      hue = "RED"
    elif mode == "LISTENING":
      pulse = 0.55 + 0.45 * audio_boost
      hue = "RED"
    elif mode == "THINKING":
      pulse = 0.55 + 0.35 * math.sin(t * 9.0)
      hue = "RED"
    elif mode == "SPEAKING":
      pulse = 0.65 + 0.35 * abs(math.sin(t * 11.0))
      hue = "RED"
    else:
      pulse = 0.25
      hue = "RED"

    self.canvas.delete("all")

    panel_w = base_r * 1.55
    panel_h = base_r * 2.45
    self.canvas.create_rectangle(
        cx - panel_w,
        cy - panel_h * 0.62,
        cx + panel_w,
        cy + panel_h * 0.55,
        fill="#0d0e11",
        outline="#262930",
        width=3,
    )

    badge_y1 = cy - panel_h * 0.55
    badge_y2 = badge_y1 + base_r * 0.22
    self.canvas.create_rectangle(
        cx - base_r * 0.95,
        badge_y1,
        cx,
        badge_y2,
        fill="#1e4b7a",
        outline="#7a828e",
        width=2,
    )
    self.canvas.create_rectangle(
        cx,
        badge_y1,
        cx + base_r * 0.95,
        badge_y2,
        fill="#141619",
        outline="#7a828e",
        width=2,
    )
    font_size = max(10, int(base_r * 0.10))
    self.canvas.create_text(
        cx - base_r * 0.47,
        (badge_y1 + badge_y2) / 2,
        text="HAL",
        fill="#f0f4f8",
        font=("Helvetica", font_size, "bold"),
    )
    self.canvas.create_text(
        cx + base_r * 0.47,
        (badge_y1 + badge_y2) / 2,
        text="9000",
        fill="#f0f4f8",
        font=("Helvetica", font_size, "bold"),
    )

    rings = [
        (1.06, "#5a606b", "#181a1f", 4),
        (0.96, "#9aa2b1", "#101216", 5),
        (0.86, "#3a3f47", "#07080a", 3),
    ]
    for scale, outline_col, fill_col, width in rings:
      r = base_r * scale
      self.canvas.create_oval(
          cx - r,
          cy - r,
          cx + r,
          cy + r,
          fill=fill_col,
          outline=outline_col,
          width=width,
      )

    steps = 16
    for i in range(steps, 0, -1):
      frac = i / steps
      r = base_r * 0.78 * frac
      intensity = pulse * (1.15 - 0.85 * frac)
      if hue == "AMBER":
        col = self._hex_rgb(255 * intensity, 155 * intensity, 15 * intensity)
      else:
        col = self._hex_rgb(255 * intensity, 18 * intensity, 10 * intensity)
      self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill=col, outline="")

    core_r = base_r * (0.11 + 0.05 * pulse)
    if hue == "AMBER":
      core_col = self._hex_rgb(255, 235 * min(1.0, pulse + 0.2), 140 * pulse)
    else:
      core_col = self._hex_rgb(255, 190 * min(1.0, pulse + 0.15), 95 * pulse)
    self.canvas.create_oval(
        cx - core_r,
        cy - core_r,
        cx + core_r,
        cy + core_r,
        fill=core_col,
        outline="",
    )

    glint_r = base_r * 0.58
    self.canvas.create_arc(
        cx - glint_r,
        cy - glint_r,
        cx + glint_r,
        cy + glint_r,
        start=112,
        extent=42,
        style=tk.ARC,
        outline="#ff9a8a" if hue == "RED" else "#ffd98a",
        width=max(2, int(base_r * 0.025)),
    )

    grill_top = cy + base_r * 1.15
    grill_bot = cy + panel_h * 0.48
    self.canvas.create_rectangle(
        cx - base_r * 0.95,
        grill_top,
        cx + base_r * 0.95,
        grill_bot,
        fill="#111317",
        outline="#2d3139",
        width=2,
    )

    status_font = max(10, int(base_r * 0.075))
    self.canvas.create_text(
        cx,
        h - 32,
        text=f"[{mode}] {subtitle}",
        fill="#9aa2b1",
        font=("Helvetica", status_font),
        width=w - 40,
    )

    self.root.after(33, self._animate)

  def run(self) -> None:
    self.root.mainloop()


# ==========================================
# UTILITAIRES AUDIO & TEXTE
# ==========================================
def normalize_text(text: str) -> str:
  nfkd = unicodedata.normalize("NFKD", text.lower())
  no_accents = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
  return re.sub(r"\s+", " ", no_accents).strip()


def to_mono(indata: np.ndarray) -> np.ndarray:
  if indata.ndim > 1 and indata.shape[1] > 1:
    return indata.mean(axis=1, keepdims=True)
  return indata


def compute_rms(samples: np.ndarray) -> float:
  return float(np.sqrt(np.mean(np.square(samples))))


def rms_to_threshold(noise_rms: float) -> float:
  return max(noise_rms * SPEECH_MULTIPLIER, MIN_SPEECH_RMS)


def check_wake_word(transcript: str) -> tuple[bool, str]:
  pattern = (
      r"\b(?:l['’])?(?:"
      + "|".join(re.escape(w) for w in WAKE_WORDS)
      + r")\b[:,!?. ]*"
  )
  detected = bool(re.search(pattern, transcript, flags=re.IGNORECASE))
  cleaned = re.sub(pattern, " ", transcript, flags=re.IGNORECASE).strip()
  cleaned = re.sub(r"\s+", " ", cleaned)
  return detected, cleaned


def is_otis_situation_question(transcript: str) -> bool:
  norm = normalize_text(transcript)
  has_bonne_situation = bool(
      re.search(
          r"\b(?:c\s*est|est\s*ce|restez\s+en)?\s*(?:une\s+|la\s+)?bonne\s+situation\b",
          norm,
      )
  )
  has_situation_target = bool(
      re.search(
          r"\bsituation\b(?:\W+\w+){0,4}\W+\b(?:ya|ia|intelligence\s+artificielle|scribe|scrib|assistant|assistants)\b",
          norm,
      )
  )
  return has_bonne_situation or has_situation_target


def is_direct_demo_question(transcript: str) -> bool:
  norm = normalize_text(transcript)
  has_demo = any(
      re.search(r"\b" + re.escape(normalize_text(k)) + r"\b", norm)
      for k in DEMO_KEYWORDS
  )
  has_question = "?" in transcript or bool(
      re.search(
          r"\b(comment|pourquoi|quoi|quel|quelle|quels|quelles|explique|expliquer|presente|presenter|marche|marcher|fonctionne|fonctionner|montre|montrer|lance|lancer)\b",
          norm,
      )
  )
  return has_demo and has_question


# ==========================================
# CALIBRAGE AMBIANT
# ==========================================
def calibrate_ambient(
    shared: AssistantSharedState, seconds: float = CALIBRATION_SECONDS
) -> tuple[float, float]:
  print(f"\n📏 Calibrage du bruit ambiant pendant {seconds:.0f}s...")
  shared.update(mode="CALIB", subtitle="Calibrage acoustique en cours...")

  q: queue.Queue[np.ndarray] = queue.Queue()
  rms_samples: list[float] = []
  start = time.time()

  with sd.InputStream(
      device=INPUT_DEVICE,
      samplerate=RECORD_SAMPLERATE,
      channels=RECORD_CHANNELS,
      blocksize=BLOCK_SIZE,
      callback=lambda indata, f, t, s: q.put(indata.copy()),
  ):
    while not shared.stop_event.is_set():
      elapsed = time.time() - start
      if elapsed >= seconds:
        break
      try:
        indata = q.get(timeout=0.1)
        rms = compute_rms(to_mono(indata))
        rms_samples.append(rms)
        remaining = max(0.0, seconds - elapsed)
        shared.update(
            rms=rms,
            subtitle=f"Calibrage silencieux ({remaining:.0f}s restantes)...",
        )
        sys.stdout.write(
            f"\r[📏 CALIB {elapsed:4.1f}s / {seconds:.0f}s | RMS: {rms:.4f} | "
            f"Reste: {remaining:4.1f}s] "
        )
        sys.stdout.flush()
      except queue.Empty:
        continue

  noise_rms = float(np.median(rms_samples)) if rms_samples else 0.002
  threshold = rms_to_threshold(noise_rms)
  print(
      f"\n✅ Calibrage terminé — Bruit médian : {noise_rms:.4f} | "
      f"Seuil parole : {threshold:.4f}"
  )
  return noise_rms, threshold


# ==========================================
# ÉCOUTE CONTINUE
# ==========================================
def listen_continuous(
    shared: AssistantSharedState,
    noise_rms: float,
    speech_threshold: float,
    allow_enter: bool = ALLOW_ENTER_TRIGGER,
) -> tuple[bool, bool, float, float, float]:
  q: queue.Queue[np.ndarray] = queue.Queue()
  shared.manual_trigger.clear()

  pre_roll: list[np.ndarray] = []
  recorded_frames: list[np.ndarray] = []
  block_rms_history: list[float] = []
  above_count = 0
  speaking = False
  forced_by_enter = False
  speech_start_time = 0.0
  last_voice_time = 0.0

  shared.update(
      mode="IDLE",
      threshold=speech_threshold,
      subtitle="En veille — dites 'Assistant...' ou cliquez sur l'œil",
  )
  print("\n👂 Écoute continue active (dis 'Assistant / Assistants ...')...")

  with sd.InputStream(
      device=INPUT_DEVICE,
      samplerate=RECORD_SAMPLERATE,
      channels=RECORD_CHANNELS,
      blocksize=BLOCK_SIZE,
      callback=lambda indata, f, t, s: q.put(indata.copy()),
  ):
    while not shared.stop_event.is_set():
      try:
        indata = q.get(timeout=0.1)
      except queue.Empty:
        if allow_enter and shared.manual_trigger.is_set() and not speaking:
          shared.manual_trigger.clear()
          above_count = 0
          speaking = True
          forced_by_enter = True
          speech_start_time = time.time()
          last_voice_time = speech_start_time
          recorded_frames = list(pre_roll)
          block_rms_history = [compute_rms(b) for b in recorded_frames]
          shared.update(mode="LISTENING", subtitle="Écoute forcée en cours...")
          print("\n🎙️ Capture forcée...")
        continue

      mono = to_mono(indata)
      rms = compute_rms(mono)
      now = time.time()

      if not speaking:
        pre_roll.append(mono)
        if len(pre_roll) > PRE_ROLL_BLOCKS:
          pre_roll.pop(0)

        if rms < speech_threshold * 0.75:
          noise_rms = (1.0 - ADAPTIVE_NOISE_ALPHA) * noise_rms + (
              ADAPTIVE_NOISE_ALPHA * rms
          )
          speech_threshold = rms_to_threshold(noise_rms)

        if rms >= speech_threshold:
          above_count += 1
        else:
          above_count = 0

        shared.update(rms=rms, threshold=speech_threshold)
        sys.stdout.write(
            f"\r[👂 VEILLE | RMS: {rms:.4f} / Seuil: {speech_threshold:.4f}] "
        )
        sys.stdout.flush()

        triggered_manual = allow_enter and shared.manual_trigger.is_set()
        if triggered_manual or (above_count >= START_SPEECH_BLOCKS):
          forced_by_enter = triggered_manual
          shared.manual_trigger.clear()
          above_count = 0
          speaking = True
          speech_start_time = now
          last_voice_time = now
          recorded_frames = list(pre_roll)
          recorded_frames.append(mono)
          block_rms_history = [compute_rms(b) for b in recorded_frames]
          shared.update(mode="LISTENING", rms=rms, subtitle="Je vous écoute...")
          print("\n🎙️ Parole détectée, enregistrement...")
      else:
        recorded_frames.append(mono)
        block_rms_history.append(rms)
        if rms >= speech_threshold:
          last_voice_time = now

        elapsed_speech = now - speech_start_time
        silence_elapsed = now - last_voice_time
        shared.update(rms=rms)

        sys.stdout.write(
            f"\r[🔴 PAROLE {elapsed_speech:4.1f}s | RMS: {rms:.4f} | "
            f"Silence: {silence_elapsed:3.1f}s] "
        )
        sys.stdout.flush()

        if (
            silence_elapsed >= SILENCE_DURATION
            or elapsed_speech >= MAX_RECORD_SECONDS
        ):
          print("\n⏹️ Fin de prise de parole.")
          break

  if shared.stop_event.is_set() or not recorded_frames:
    return False, False, 0.0, noise_rms, speech_threshold

  peak_rms = max(block_rms_history) if block_rms_history else 0.0
  if not forced_by_enter and peak_rms < MIN_SEGMENT_PEAK_RMS:
    print(
        f"\n⏭️ Niveau trop faible (pic RMS {peak_rms:.4f} <"
        f" {MIN_SEGMENT_PEAK_RMS:.4f}), ignoré."
    )
    return False, False, 0.0, noise_rms, speech_threshold

  audio_data = np.concatenate(recorded_frames, axis=0)
  duration_sec = float(len(audio_data)) / float(RECORD_SAMPLERATE)
  sf.write(AUDIO_INPUT_PATH, audio_data, RECORD_SAMPLERATE)
  return True, forced_by_enter, duration_sec, noise_rms, speech_threshold


# ==========================================
# OUTILS : SPEECH-TO-TEXT & SPEAK
# ==========================================
def run_speech_to_text(audio_path: str) -> dict:
  if not os.path.exists(audio_path):
    return {"transcript": "", "wake_word_detected": False, "cleaned_text": ""}

  result = whisper_model.transcribe(
      audio_path,
      language="fr",
      fp16=(device == "cuda"),
      condition_on_previous_text=False,
      initial_prompt=WHISPER_INITIAL_PROMPT,
  )
  text = result.get("text", "").strip()
  norm_text = normalize_text(text)
  norm_hallucinations = {normalize_text(h) for h in WHISPER_HALLUCINATIONS}
  if len(text) < 2 or norm_text in norm_hallucinations:
    return {"transcript": "", "wake_word_detected": False, "cleaned_text": ""}

  wake_detected, cleaned_text = check_wake_word(text)
  return {
      "transcript": text,
      "wake_word_detected": wake_detected,
      "cleaned_text": cleaned_text,
  }


def run_speak(
    shared: AssistantSharedState, text: str, output_wav: str = AUDIO_OUTPUT_PATH
) -> None:
  cleaned = text.strip()
  if not cleaned:
    return

  display_sub = cleaned if len(cleaned) <= 110 else cleaned[:107] + "..."
  shared.update(mode="SPEAKING", subtitle=display_sub)
  piper_cmd = (
      [PIPER_BIN, "--model", PIPER_MODEL, "--output_file", output_wav]
      if PIPER_BIN
      else [
          sys.executable,
          "-m",
          "piper",
          "--model",
          PIPER_MODEL,
          "--output_file",
          output_wav,
      ]
  )
  subprocess.run(piper_cmd, input=cleaned, text=True, check=True)

  if PAPLAY_BIN:
    subprocess.run([PAPLAY_BIN, output_wav], check=False)
  elif FFPLAY_BIN:
    subprocess.run(
        [FFPLAY_BIN, "-nodisp", "-autoexit", output_wav],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
  else:
    print("⚠️ Aucun lecteur audio trouvé (paplay ou ffplay).")


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "speak",
            "description": (
                "Prononce un message à voix haute via la synthèse vocale."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": (
                            "Texte court (1 à 2 phrases), sans markdown ni"
                            " caractères spéciaux, prêt pour la lecture orale."
                        ),
                    }
                },
                "required": ["text"],
            },
        },
    },
]

DECISION_SYSTEM_PROMPT = """Tu es l'assistant vocal d'une démonstration à CPE Lyon.
Trois démonstrations sont présentées :
1. Le robot Baxter : robot collaboratif communiquant des émotions, piloté en ROS un avec une banque de sons créée par des étudiants du MAAV.
2. La démo avatar : suivi des mouvements avec MediaPipe et animation d'un avatar en OpenGL en temps réel.
3. Le photobooth IA : interaction gestuelle avec MediaPipe pour lancer la transformation avec Stable Diffusion (signe victoire, prompt orienté ingénieur écoresponsable du futur) et imprimer (pouce en l'air).

Règles :
- Appelle l'outil speak pour répondre de manière directe, concise et naturelle (une à deux phrases maximum, sans formule grandiloquente).
- Ne pose jamais de question à la fin de ta réponse.
- Si la demande ne porte pas sur les démonstrations, réponds brièvement sans faire la morale.
- Réponds toujours en français oral, sans markdown, astérisques, tirets, émojis ni caractères spéciaux, en écrivant les nombres utiles en lettres (ex. ROS un)."""


def handle_audio_turn(
    shared: AssistantSharedState,
    chat_history: list[dict],
    audio_path: str,
    forced_by_enter: bool = False,
) -> list[dict]:
  shared.update(mode="THINKING", subtitle="Analyse vocale en cours...")
  print("📝 Tool transcribe_audio en cours...")
  stt_info = run_speech_to_text(audio_path)
  transcript = stt_info["transcript"]
  wake = stt_info["wake_word_detected"]
  cleaned = stt_info["cleaned_text"]

  print(
      f'🗣️ Transcription : "{transcript or "[vide/bruit]"}" | '
      f"Mot-clé : {'OUI' if wake else 'non'}"
  )

  if not transcript and not forced_by_enter:
    print("🤫 Silence : aucun texte exploitable.")
    return chat_history

  # L'easter egg Otis IA ne se déclenche qu'avec le mot-clé ou l'activation manuelle
  if (wake or forced_by_enter) and is_otis_situation_question(transcript):
    print("🎭 Easter egg Otis IA déclenché !")
    run_speak(shared, OTIS_IA_TIRADE, AUDIO_OUTPUT_PATH)
    chat_history.append({"role": "user", "content": transcript})
    chat_history.append({"role": "assistant", "content": OTIS_IA_TIRADE})
    if len(chat_history) > 13:
      chat_history = [chat_history[0]] + chat_history[-12:]
    return chat_history

  should_respond = wake or forced_by_enter
  if not should_respond and not STRICT_WAKE_WORD_ONLY:
    should_respond = is_direct_demo_question(transcript)

  if not should_respond:
    print("🤫 Silence : mot-clé absent.")
    return chat_history

  user_query = (
      cleaned or transcript or "Présente brièvement les trois démonstrations."
  )
  shared.update(mode="THINKING", subtitle=f"Réflexion : « {user_query} »")
  turn_messages = chat_history + [{"role": "user", "content": user_query}]

  spoke = False
  response = ollama.chat(
      model=OLLAMA_MODEL,
      messages=turn_messages,
      tools=TOOLS,
      options={"temperature": 0.25, "num_predict": 140},
  )
  msg = response["message"]
  tool_calls = msg.get("tool_calls") or []

  for call in tool_calls:
    fn_name = call["function"]["name"]
    args = call["function"].get("arguments") or {}
    if isinstance(args, str):
      args = json.loads(args)

    if fn_name == "speak":
      spoken_text = (args.get("text") or "").strip()
      if spoken_text:
        print(f"🔊 Tool speak : {spoken_text}")
        run_speak(shared, spoken_text, AUDIO_OUTPUT_PATH)
        spoke = True
        chat_history.append({"role": "user", "content": user_query})
        chat_history.append({"role": "assistant", "content": spoken_text})

  if not spoke:
    direct_text = (msg.get("content") or "").strip()
    if not direct_text:
      fallback_resp = ollama.chat(
          model=OLLAMA_MODEL,
          messages=turn_messages,
          options={"temperature": 0.3, "num_predict": 140},
      )
      direct_text = fallback_resp["message"]["content"].strip()
    if direct_text:
      print(f"🔊 Tool speak (direct) : {direct_text}")
      run_speak(shared, direct_text, AUDIO_OUTPUT_PATH)
      spoke = True
      chat_history.append({"role": "user", "content": user_query})
      chat_history.append({"role": "assistant", "content": direct_text})

  if len(chat_history) > 13:
    chat_history = [chat_history[0]] + chat_history[-12:]
  return chat_history


# ==========================================
# WORKER AUDIO / IA + LANCEMENT UI
# ==========================================
def audio_worker(shared: AssistantSharedState) -> None:
  chat_history = [{"role": "system", "content": DECISION_SYSTEM_PROMPT}]
  noise_rms, speech_threshold = calibrate_ambient(shared, CALIBRATION_SECONDS)

  print("✅ Mode continu prêt.")

  while not shared.stop_event.is_set():
    print("-" * 60)
    captured, forced_by_enter, duration_sec, noise_rms, speech_threshold = (
        listen_continuous(
            shared,
            noise_rms,
            speech_threshold,
            allow_enter=ALLOW_ENTER_TRIGGER,
        )
    )

    if shared.stop_event.is_set():
      break

    if not captured:
      continue

    if not forced_by_enter and duration_sec < MIN_SPEECH_SECONDS:
      print(
          f"⏭️ Extrait trop court ({duration_sec:.2f}s <"
          f" {MIN_SPEECH_SECONDS:.2f}s), ignoré."
      )
      continue

    chat_history = handle_audio_turn(
        shared=shared,
        chat_history=chat_history,
        audio_path=AUDIO_INPUT_PATH,
        forced_by_enter=forced_by_enter,
    )

    time.sleep(0.2)

  print("Arrêt du worker audio HAL 9000.")


def main() -> None:
  shared = AssistantSharedState()
  ui = Hal9000UI(shared)

  worker = threading.Thread(target=audio_worker, args=(shared,), daemon=True)
  worker.start()

  try:
    ui.run()
  except KeyboardInterrupt:
    shared.stop_event.set()


if __name__ == "__main__":
  main()
