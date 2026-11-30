import argparse
import base64
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import subprocess
import sys
import threading
import time
import warnings
import cv2
import mediapipe as mp
import numpy as np
import requests

# SUPPRESSION WARNINGS
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------- CONFIG ----------
WEBUI_URL = "http://127.0.0.1:7860/sdapi/v1/img2img"
API_HOST = "127.0.0.1"
API_PORT = 8765

DEFAULT_PROMPT = (
    "comic book style, ligne claire art, clean line art, cel shading, "
    "group of people transformed into giant mecha robots, "
    "metallic armor, glowing eyes, mechanical arms, robot helmets, "
    "professional robot transformation scene"
)

PROMPT = DEFAULT_PROMPT

NEGATIVE_PROMPT = (
    "photorealistic, 3d render, blurry, deformed, ugly, low quality, sketch,"
    " watercolor, messy lines, painterly, anime style, wrinkles, uniform wall,"
    " plain background, empty room, no robot, contemporary furniture, bad"
    " anatomy, extra limbs, deformed hands, mutated, disfigured"
)

# Format caméra validé WSL / V4L2
CAMERA_WIDTH, CAMERA_HEIGHT = 1280, 720
CAMERA_FPS = 30
WIDTH, HEIGHT = 1280, 720

# PARAMÈTRES IA
DENOISING_STRENGTH = 0.62
CFG_SCALE = 7.5
STEPS = 28
SEED = -1
SAMPLER_NAME = "DPM++ 2M Karras"

# LOGO TEMPLATE
LOGO_TEMPLATE_PATH = "./logo/CPE_template_A6_paysage_small.png"

# DÉTECTION GESTE - durées requises
GESTURE_HOLD_DURATION = 1.0  # 1 seconde pour valider un geste
GESTURE_COOLDOWN = 0.1  # Cooldown après geste

# Écran portrait 1080x1920 divisé en 3 fenêtres
SCREEN_WIDTH = 1080
SCREEN_HEIGHT = 1920
TITLEBAR_HEIGHT = 52

AVAILABLE_HEIGHT = SCREEN_HEIGHT - 3 * TITLEBAR_HEIGHT
PART_HEIGHT = AVAILABLE_HEIGHT // 3

WEBCAM_HEIGHT = PART_HEIGHT
ORIGINAL_HEIGHT = PART_HEIGHT
STABLEDIFF_HEIGHT = PART_HEIGHT

WEBCAM_WIDTH = (WEBCAM_HEIGHT * 16) // 9
ORIGINAL_WIDTH = (ORIGINAL_HEIGHT * 16) // 9
STABLEDIFF_WIDTH = (STABLEDIFF_HEIGHT * 16) // 9

PRINTER_NAME = "HP_Color_LaserJet_5700"
PRINTER_OPTIONS = [
    "-o",
    "media=A6",
    "-o",
    "InputSlot=Tray2",
    "-o",
    "mediaType=HP-Brochure-Glossy-200g",
    "-o",
    "orientation-requested=4",
    "-o",
    "fit-to-page",
    "-o",
    "print-quality=5",
]

OUT_DIR = "../result_API_1111"
os.makedirs(OUT_DIR, exist_ok=True)

# GLOBALES
last_final_imgs = []
last_final_paths = []
state = "waiting_victory"
gesture_message = "Signe V, Espace ou Voix"
NO_PRINT = False
N_IMAGES = 1
logo_template = None
printing = False

# GESTION GESTES STABLES
victory_start_time = None
thumbs_start_time = None
last_gesture_time = 0

# SYNCHRONISATION API AGENT <-> BOUCLE OPENCV
API_LOCK = threading.Lock()
API_COMMANDS = {
    "new_prompt": None,
    "trigger": False,
    "print": False,
}

# INITIALISATION MEDIAPIPE
if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
  mp_hands = mp.solutions.hands.Hands(
      static_image_mode=False, max_num_hands=2, min_detection_confidence=0.7
  )
else:
  raise RuntimeError(
      "MediaPipe n'a pas 'solutions.hands'. "
      "Exécutez dans votre venv: pip install --upgrade 'mediapipe<0.10.15'"
  )


# ==========================================
# SERVEUR HTTP POUR L'AGENT VOCAL (PORT 8765)
# ==========================================
class PhotoboothAPIHandler(BaseHTTPRequestHandler):

  def _send_json(self, code: int, payload: dict):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    self.send_response(code)
    self.send_header("Content-Type", "application/json; charset=utf-8")
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)

  def _read_json(self) -> dict:
    length = int(self.headers.get("Content-Length", 0))
    if length <= 0:
      return {}
    try:
      return json.loads(self.rfile.read(length).decode("utf-8"))
    except json.JSONDecodeError:
      return {}

  def do_GET(self):
    if self.path == "/status":
      with API_LOCK:
        payload = {
            "state": state,
            "printing": printing,
            "prompt": PROMPT,
            "photos_count": len(last_final_paths),
        }
      self._send_json(200, payload)
    else:
      self._send_json(404, {"error": "Endpoint inconnu"})

  def do_POST(self):
    data = self._read_json()

    if self.path == "/prompt":
      new_prompt = (data.get("prompt") or "").strip()
      if not new_prompt:
        self._send_json(400, {"ok": False, "error": "Champ 'prompt' manquant"})
        return
      with API_LOCK:
        API_COMMANDS["new_prompt"] = new_prompt
      self._send_json(
          200,
          {
              "ok": True,
              "message": "Nouveau style enregistré",
              "prompt": new_prompt,
          },
      )

    elif self.path == "/trigger":
      with API_LOCK:
        if state == "countdown":
          self._send_json(
              409, {"ok": False, "error": "Prise de photo déjà en cours"}
          )
          return
        if printing:
          self._send_json(
              409, {"ok": False, "error": "Impression en cours, patientez"}
          )
          return
        API_COMMANDS["trigger"] = True
      self._send_json(
          200, {"ok": True, "message": "Compte à rebours déclenché"}
      )

    elif self.path == "/print":
      with API_LOCK:
        if printing:
          self._send_json(
              409, {"ok": False, "error": "Impression déjà en cours"}
          )
          return
        if len(last_final_paths) < (N_IMAGES + 1):
          self._send_json(
              400, {"ok": False, "error": "Aucune photo disponible à imprimer"}
          )
          return
        API_COMMANDS["print"] = True
      self._send_json(200, {"ok": True, "message": "Impression lancée"})

    else:
      self._send_json(404, {"error": "Endpoint inconnu"})

  def log_message(self, format, *args):
    # Désactive les logs HTTP bruts pour ne pas polluer le terminal
    pass


def start_api_server():
  server = ThreadingHTTPServer((API_HOST, API_PORT), PhotoboothAPIHandler)
  t = threading.Thread(target=server.serve_forever, daemon=True)
  t.start()
  print(f"✓ API Photobooth active sur http://{API_HOST}:{API_PORT}")
  return server


# ==========================================
# CAMÉRA, GESTES & RENDU OPENCV
# ==========================================
def open_optimized_camera(device_index):
  cap = cv2.VideoCapture(device_index, cv2.CAP_V4L2)
  if not cap.isOpened():
    cap = cv2.VideoCapture(device_index)

  if cap.isOpened():
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for _ in range(3):
      cap.read()
  return cap


def load_logo_template():
  global logo_template
  if os.path.exists(LOGO_TEMPLATE_PATH):
    logo_template = cv2.imread(LOGO_TEMPLATE_PATH, cv2.IMREAD_UNCHANGED)
    if logo_template is not None:
      print(f"✓ Logo template chargé: {logo_template.shape}")
    else:
      print(f"⚠ Erreur chargement {LOGO_TEMPLATE_PATH}")
  else:
    print(f"⚠ Logo template introuvable: {LOGO_TEMPLATE_PATH}")


def apply_logo_overlay(image):
  global logo_template
  if logo_template is None:
    return image

  img_h, img_w = image.shape[:2]
  logo_h, logo_w = logo_template.shape[:2]

  if logo_w != img_w or logo_h != img_h:
    logo_resized = cv2.resize(
        logo_template, (img_w, img_h), interpolation=cv2.INTER_AREA
    )
  else:
    logo_resized = logo_template

  if logo_resized.shape[2] == 4:
    alpha = logo_resized[:, :, 3] / 255.0
    result = image.copy() if image.shape[2] == 3 else image[:, :, :3].copy()

    for c in range(3):
      result[:, :, c] = (
          alpha * logo_resized[:, :, c] + (1 - alpha) * result[:, :, c]
      )
    return result
  else:
    return cv2.addWeighted(image, 0.7, logo_resized[:, :, :3], 0.3, 0)


def find_first_camera():
  print("TEST CAMERAS V4L2/MJPEG (0, 1, 2, 3)...")
  for i in [0, 1, 2, 3, 4]:
    try:
      print(f"  Test {i}...", end=" ")
      cap = open_optimized_camera(i)
      if not cap.isOpened():
        print("NON")
        continue
      ret, frame = cap.read()
      cap.release()
      if ret and frame is not None and frame.size > 0:
        print(f"OK ({frame.shape[1]}x{frame.shape[0]})")
        return i
      print("no frame")
    except Exception as e:
      print(f"crash ({e})")
  print("AUCUNE CAMERA DETECTEE")
  return None


def img_to_b64(path):
  with open(path, "rb") as f:
    return base64.b64encode(f.read()).decode("utf-8")


def detect_gestures(frame):
  rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
  hands_results = mp_hands.process(rgb_frame)
  victory_detected = False
  thumbs_up_detected = False

  if hands_results.multi_hand_landmarks:
    for hand_landmarks in hands_results.multi_hand_landmarks:
      h, w = frame.shape[:2]
      landmarks = np.array(
          [[lm.x * w, lm.y * h] for lm in hand_landmarks.landmark]
      )

      index_tip_y = landmarks[8][1]
      middle_tip_y = landmarks[12][1]
      ring_tip_y = landmarks[16][1]
      pinky_tip_y = landmarks[20][1]
      index_base_y = landmarks[5][1]
      middle_base_y = landmarks[9][1]

      if (
          index_tip_y < index_base_y - 40
          and middle_tip_y < middle_base_y - 40
          and ring_tip_y > landmarks[13][1]
          and pinky_tip_y > landmarks[17][1]
      ):
        victory_detected = True

      thumb_tip_y = landmarks[4][1]
      thumb_base_y = landmarks[1][1]
      index_tip_y_thumb = landmarks[8][1]

      if (
          thumb_tip_y < thumb_base_y - 60
          and index_tip_y_thumb > landmarks[6][1]
      ):
        thumbs_up_detected = True

  return victory_detected, thumbs_up_detected


def check_stable_gesture(victory_now, thumbs_now):
  global victory_start_time, thumbs_start_time, last_gesture_time, state
  current_time = time.time()

  if current_time - last_gesture_time < GESTURE_COOLDOWN:
    return None, 0.0, thumbs_now, victory_now

  if state == "ready_print":
    if thumbs_now and victory_now:
      victory_now = False

  if thumbs_now:
    if thumbs_start_time is None:
      thumbs_start_time = current_time
    held_duration = current_time - thumbs_start_time
    if held_duration >= GESTURE_HOLD_DURATION:
      thumbs_start_time = None
      victory_start_time = None
      last_gesture_time = current_time
      return "thumbs", held_duration, thumbs_now, victory_now
    else:
      victory_start_time = None
      return "thumbs_holding", held_duration, thumbs_now, victory_now
  else:
    thumbs_start_time = None

  if victory_now:
    if victory_start_time is None:
      victory_start_time = current_time
    held_duration = current_time - victory_start_time
    if held_duration >= GESTURE_HOLD_DURATION:
      victory_start_time = None
      thumbs_start_time = None
      last_gesture_time = current_time
      return "victory", held_duration, thumbs_now, victory_now
    else:
      return "victory_holding", held_duration, thumbs_now, victory_now
  else:
    victory_start_time = None

  return None, 0.0, thumbs_now, victory_now


def draw_gesture_circle(frame, x, y, color, size=35):
  cv2.circle(frame, (x, y), size, color, 6)


def draw_progress_bar(frame, x, y, w, h, progress):
  cv2.rectangle(frame, (x, y), (x + w, y + h), (100, 100, 100), -1)
  filled_w = int(w * min(1.0, max(0.0, progress)))
  cv2.rectangle(frame, (x, y), (x + filled_w, y + h), (0, 255, 0), -1)
  cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 2)


def draw_gesture_overlay(
    frame,
    w,
    h,
    gesture_status,
    gesture_progress,
    thumbs_detected,
    victory_detected,
):
  global state, gesture_message, NO_PRINT, N_IMAGES, printing, PROMPT
  overlay = frame.copy()

  # Aperçu discret du prompt actif en bas
  short_prompt = (PROMPT[:68] + "...") if len(PROMPT) > 71 else PROMPT
  cv2.putText(
      frame,
      f"Style: {short_prompt}",
      (15, h - 42),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.55,
      (220, 255, 220),
      1,
  )

  if state == "waiting_victory":
    cv2.rectangle(overlay, (0, 0), (w, h // 3), (150, 100, 0), -1)
    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
    cv2.putText(
        frame,
        gesture_message,
        (30, 50),
        cv2.FONT_HERSHEY_DUPLEX,
        1.0,
        (255, 255, 255),
        3,
    )
    cv2.putText(
        frame,
        "SIGNE V / ESPACE / AGENT",
        (w // 2 - 260, h - 75),
        cv2.FONT_HERSHEY_DUPLEX,
        1.1,
        (255, 255, 255),
        2,
    )
    if victory_detected:
      cv2.putText(
          frame,
          "V",
          (w - 170, 95),
          cv2.FONT_HERSHEY_DUPLEX,
          1.5,
          (255, 255, 255),
          3,
      )
    if gesture_status == "victory_holding":
      draw_gesture_circle(frame, w - 100, 80, (255, 255, 0))
      progress = gesture_progress / GESTURE_HOLD_DURATION
      draw_progress_bar(frame, w - 200, 120, 180, 30, progress)
      cv2.putText(
          frame,
          f"{gesture_progress:.1f}s",
          (w - 80, 170),
          cv2.FONT_HERSHEY_SIMPLEX,
          1.0,
          (255, 255, 255),
          2,
      )
    if NO_PRINT:
      cv2.putText(
          frame,
          f"[NO_PRINT x{N_IMAGES}]",
          (15, h - 15),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.6,
          (0, 0, 255),
          2,
      )

  elif state == "ready_print":
    cv2.rectangle(overlay, (0, 0), (w, h // 3), (150, 100, 0), -1)
    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

    if printing:
      cv2.putText(
          frame,
          "IMPRESSION EN COURS",
          (30, 60),
          cv2.FONT_HERSHEY_DUPLEX,
          1.2,
          (255, 165, 0),
          3,
      )
      cv2.putText(
          frame,
          "Attendez...",
          (30, 110),
          cv2.FONT_HERSHEY_DUPLEX,
          1.0,
          (255, 255, 255),
          2,
      )
    else:
      cv2.putText(
          frame,
          "IMAGE PRETE !",
          (30, 55),
          cv2.FONT_HERSHEY_DUPLEX,
          1.2,
          (255, 255, 255),
          3,
      )
      cv2.putText(
          frame,
          "POUCE / [A] = IMPRIMER",
          (30, 95),
          cv2.FONT_HERSHEY_DUPLEX,
          1.0,
          (255, 255, 255),
          2,
      )
      cv2.putText(
          frame,
          "SIGNE V / [ESPACE] = REJOUER",
          (30, 130),
          cv2.FONT_HERSHEY_DUPLEX,
          0.95,
          (255, 255, 255),
          2,
      )

      if thumbs_detected:
        cv2.putText(
            frame,
            "POUCE",
            (w - 220, 175),
            cv2.FONT_HERSHEY_DUPLEX,
            1.3,
            (255, 255, 255),
            3,
        )
      if victory_detected:
        cv2.putText(
            frame,
            "V",
            (w - 170, 95),
            cv2.FONT_HERSHEY_DUPLEX,
            1.5,
            (255, 255, 255),
            3,
        )

      if gesture_status == "thumbs_holding":
        draw_gesture_circle(frame, w - 100, 160, (255, 255, 0))
        progress = gesture_progress / GESTURE_HOLD_DURATION
        draw_progress_bar(frame, w - 250, 200, 220, 30, progress)
        cv2.putText(
            frame,
            f"{gesture_progress:.1f}s",
            (w - 80, 250),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
        )
      elif gesture_status == "victory_holding":
        draw_gesture_circle(frame, w - 100, 80, (255, 255, 0))
        progress = gesture_progress / GESTURE_HOLD_DURATION
        draw_progress_bar(frame, w - 200, 120, 180, 30, progress)
        cv2.putText(
            frame,
            f"{gesture_progress:.1f}s",
            (w - 80, 170),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
        )

    if NO_PRINT:
      cv2.putText(
          frame,
          "[SIMULATION]",
          (15, h - 15),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.6,
          (0, 0, 255),
          2,
      )

  return frame


def _run_print_task():
  global last_final_paths, NO_PRINT, N_IMAGES, printing
  expected = N_IMAGES + 1
  if len(last_final_paths) < expected:
    print(f"Images manquantes: {len(last_final_paths)}/{expected}")
    printing = False
    return

  print(f"\nPRINTER {'SIMULATION' if NO_PRINT else 'HP'} {PRINTER_NAME}")
  images_to_print = last_final_paths[-expected:]

  if NO_PRINT:
    for i, img in enumerate(images_to_print, 1):
      label = "WEBCAM" if "_input" in img else f"IA{i-1}"
      print(f"  {label}: {os.path.basename(img)} OK")
      time.sleep(0.3)
    print(f"SIMULATION OK - {expected} images\n")
  else:
    for i, img in enumerate(images_to_print, 1):
      label = "WEBCAM" if "_input" in img else "IA"
      cmd = (
          ["lp", "-d", PRINTER_NAME, "-o", "job-sheets=none", "-s"]
          + PRINTER_OPTIONS
          + [img]
      )
      try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
        )
        status_str = "OK" if result.returncode == 0 else "ERREUR COMMANDE"
      except FileNotFoundError:
        status_str = 'ERREUR: Commande "lp" introuvable sur le système'
      except Exception as e:
        status_str = f"ERREUR: {e}"
      print(f"  {label} {i}/{expected} -> {status_str}")
      time.sleep(0.5)

  printing = False
  print("IMPRESSION TERMINEE\n")


def print_images():
  """Lance l'impression en tâche de fond (non bloquante)"""
  global printing
  if printing:
    print("IMPRESSION DEJA EN COURS")
    return
  printing = True
  threading.Thread(target=_run_print_task, daemon=True).start()


def call_api_images(frame_bgr, capture_ts):
  global N_IMAGES, last_final_paths, PROMPT
  try:
    frame_with_logo = apply_logo_overlay(frame_bgr)
    orig_path = os.path.join(OUT_DIR, f"{capture_ts}_input.png")
    cv2.imwrite(orig_path, frame_with_logo)
    print(f"Original + Logo: {orig_path}")
    last_final_paths.append(orig_path)

    img_path = os.path.join(OUT_DIR, f"{capture_ts}_resized.png")
    cv2.imwrite(img_path, frame_bgr)

    payload = {
        "prompt": PROMPT,
        "negative_prompt": NEGATIVE_PROMPT,
        "init_images": [img_to_b64(img_path)],
        "width": WIDTH,
        "height": HEIGHT,
        "denoising_strength": DENOISING_STRENGTH,
        "seed": SEED,
        "steps": STEPS,
        "cfg_scale": CFG_SCALE,
        "sampler_name": SAMPLER_NAME,
        "batch_size": 1,
        "n_iter": N_IMAGES,
    }

    print(
        f"API SD -> {N_IMAGES} images (Prompt: {PROMPT[:50]}..., CFG={CFG_SCALE},"
        f" Denoise={DENOISING_STRENGTH})..."
    )
    r = requests.post(WEBUI_URL, json=payload, timeout=180)

    if r.status_code != 200:
      print(f"API SD ERREUR {r.status_code}")
      return None

    result = r.json()
    if len(result.get("images", [])) < N_IMAGES:
      print(f"Moins de {N_IMAGES} images renvoyées")
      return None

    paths = []
    for i, b64_img in enumerate(result["images"][:N_IMAGES]):
      if "," in b64_img:
        b64_img = b64_img.split(",", 1)[1]

      temp_path = os.path.join(OUT_DIR, f"{capture_ts}_IA{i+1}_temp.png")
      with open(temp_path, "wb") as f:
        f.write(base64.b64decode(b64_img))

      img = cv2.imread(temp_path)
      img_with_logo = apply_logo_overlay(img)

      out_path = os.path.join(OUT_DIR, f"{capture_ts}_IA{i+1}.png")
      cv2.imwrite(out_path, img_with_logo)
      os.remove(temp_path)

      paths.append(out_path)
      last_final_paths.append(out_path)
      print(f"IA{i+1} + Logo: {out_path}")

    return paths
  except Exception as e:
    print(f"API SD Exception: {e}")
    return None


def countdown_flash_live(cap):
  start = time.time()
  while time.time() - start < 4.0:
    ret, frame = cap.read()
    if not ret:
      return None

    display = frame.copy()
    remaining = 4.0 - (time.time() - start)
    blue_overlay = np.ones_like(display) * [150, 100, 0]
    display = cv2.addWeighted(
        blue_overlay.astype(np.uint8), 0.4, display.astype(np.uint8), 0.6, 0
    )

    if remaining > 3.0:
      text = "PREPAREZ-VOUS"
      text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 6)[0]
      text_x = (CAMERA_WIDTH - text_size[0]) // 2
      cv2.putText(
          display,
          text,
          (text_x, CAMERA_HEIGHT // 2),
          cv2.FONT_HERSHEY_SIMPLEX,
          2.0,
          (255, 255, 255),
          6,
      )
    elif remaining > 0.5:
      count = str(max(1, int(remaining)))
      text_size = cv2.getTextSize(count, cv2.FONT_HERSHEY_SIMPLEX, 10, 16)[0]
      text_x = (CAMERA_WIDTH - text_size[0]) // 2
      text_y = (CAMERA_HEIGHT + text_size[1]) // 2
      cv2.putText(
          display,
          count,
          (text_x, text_y),
          cv2.FONT_HERSHEY_SIMPLEX,
          10,
          (255, 255, 255),
          16,
      )
    else:
      text = "PHOTO !"
      text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 3.5, 8)[0]
      text_x = (CAMERA_WIDTH - text_size[0]) // 2
      text_y = (CAMERA_HEIGHT + text_size[1]) // 2
      cv2.putText(
          display,
          text,
          (text_x, text_y),
          cv2.FONT_HERSHEY_SIMPLEX,
          3.5,
          (255, 255, 255),
          8,
      )
      cv2.imshow("Webcam", display)
      cv2.waitKey(30)
      return frame

    cv2.imshow("Webcam", display)
    if cv2.waitKey(30) & 0xFF == ord("q"):
      return None
  return None


def mouse_callback(event, x, y, flags, param):
  if event == cv2.EVENT_LBUTTONDOWN:
    if state == "ready_print" and not printing:
      print("CLIC SOURIS -> L'impression est lancée !")
      print_images()


def main(device, no_print=False, n_images=1):
  global NO_PRINT, N_IMAGES, state, gesture_message, last_final_imgs, printing, PROMPT

  NO_PRINT = no_print
  N_IMAGES = n_images
  load_logo_template()
  start_api_server()

  if device == "auto":
    device_index = find_first_camera()
    if device_index is None:
      print("ERREUR: Aucune caméra accessible.")
      return
  else:
    try:
      device_index = int(device)
    except ValueError:
      device_index = device

  print(f"Caméra choisie: index {device_index} (V4L2 1280x720 MJPEG)")
  cap = open_optimized_camera(device_index)
  if not cap.isOpened():
    print(f"Impossible d'ouvrir la caméra {device_index}")
    return

  y_start = 0
  webcam_x = (SCREEN_WIDTH - WEBCAM_WIDTH) // 2
  original_x = (SCREEN_WIDTH - ORIGINAL_WIDTH) // 2
  stablediff_x = (SCREEN_WIDTH - STABLEDIFF_WIDTH) // 2

  cv2.namedWindow("Webcam", cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
  cv2.resizeWindow("Webcam", WEBCAM_WIDTH, WEBCAM_HEIGHT)
  cv2.moveWindow("Webcam", max(0, webcam_x), y_start)

  cv2.namedWindow("Photo Originale", cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
  cv2.resizeWindow("Photo Originale", ORIGINAL_WIDTH, ORIGINAL_HEIGHT)
  cv2.moveWindow(
      "Photo Originale",
      max(0, original_x),
      y_start + WEBCAM_HEIGHT + TITLEBAR_HEIGHT,
  )
  cv2.setMouseCallback("Photo Originale", mouse_callback)

  cv2.namedWindow(
      "Image StableDiffusion", cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL
  )
  cv2.resizeWindow("Image StableDiffusion", STABLEDIFF_WIDTH, STABLEDIFF_HEIGHT)
  cv2.moveWindow(
      "Image StableDiffusion",
      max(0, stablediff_x),
      y_start + WEBCAM_HEIGHT + ORIGINAL_HEIGHT + 2 * TITLEBAR_HEIGHT,
  )
  cv2.setMouseCallback("Image StableDiffusion", mouse_callback)

  last_final_imgs = [None] * N_IMAGES
  current_display_img = None
  current_original_img = None

  print(
      "Photobooth démarré :\n"
      " - Gestes : Signe V (Photo) / Pouce (Imprimer)\n"
      " - Clavier : [Espace] (Photo), [A] (Imprimer), [R] (Reset prompt), [Q]"
      " (Quitter)\n"
      f" - API Agent : http://{API_HOST}:{API_PORT} (/prompt, /trigger,"
      " /print, /status)"
  )

  while True:
    ret, frame = cap.read()
    if not ret:
      break

    # 1. Récupération des commandes envoyées par l'agent vocal
    api_trigger = False
    api_print = False
    with API_LOCK:
      if API_COMMANDS["new_prompt"] is not None:
        PROMPT = API_COMMANDS["new_prompt"]
        API_COMMANDS["new_prompt"] = None
        print(f"🎤 API AGENT -> Nouveau prompt : {PROMPT}")
      if API_COMMANDS["trigger"]:
        api_trigger = True
        API_COMMANDS["trigger"] = False
      if API_COMMANDS["print"]:
        api_print = True
        API_COMMANDS["print"] = False

    # 2. Détection des gestes et touches clavier
    victory_now, thumbs_now = detect_gestures(frame)
    gesture_status, gesture_progress, thumbs_detected, victory_detected = (
        check_stable_gesture(victory_now, thumbs_now)
    )
    key = cv2.waitKey(1) & 0xFF

    if key == ord("r"):
      PROMPT = DEFAULT_PROMPT
      print("⌨️ CLAVIER -> Prompt réinitialisé par défaut")

    # 3. Machine à états unifiée (Gestes + Clavier + API)
    if state == "waiting_victory":
      if gesture_status == "victory" or key == 32 or api_trigger:
        source = (
            "API AGENT"
            if api_trigger
            else ("CLAVIER" if key == 32 else "SIGNE V")
        )
        print(f"{source} -> COUNTDOWN")
        state = "countdown"

    elif state == "countdown":
      frame_final = countdown_flash_live(cap)
      if frame_final is not None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        print(f"{ts} | Génération IA...")

        processing_frame = frame_final.copy()
        blue_overlay = np.ones_like(processing_frame) * [150, 100, 0]
        processing_frame = cv2.addWeighted(
            blue_overlay.astype(np.uint8),
            0.4,
            processing_frame.astype(np.uint8),
            0.6,
            0,
        )

        text = "TRAITEMENT IA EN COURS..."
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.2, 3)[0]
        text_x = (CAMERA_WIDTH - text_size[0]) // 2
        text_y = (CAMERA_HEIGHT + text_size[1]) // 2
        cv2.putText(
            processing_frame,
            text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_DUPLEX,
            1.2,
            (255, 255, 255),
            3,
        )

        cv2.imshow("Webcam", processing_frame)
        cv2.waitKey(1)

        paths = call_api_images(frame_final, ts)
        if paths and len(paths) == N_IMAGES:
          orig_path = os.path.join(OUT_DIR, f"{ts}_input.png")
          if os.path.exists(orig_path):
            current_original_img = cv2.imread(orig_path)
            cv2.imshow("Photo Originale", current_original_img)

          last_final_imgs = [cv2.imread(p) for p in paths]
          current_display_img = last_final_imgs[-1]
          cv2.imshow("Image StableDiffusion", current_display_img)
          state = "ready_print"
        else:
          state = "waiting_victory"
      else:
        state = "waiting_victory"

    elif state == "ready_print":
      if not printing and (
          gesture_status == "thumbs" or key == ord("a") or api_print
      ):
        source = (
            "API AGENT"
            if api_print
            else ("CLAVIER" if key == ord("a") else "POUCE")
        )
        print(f"{source} -> IMPRESSION")
        print_images()

      if not printing and (
          gesture_status == "victory" or key == 32 or api_trigger
      ):
        source = (
            "API AGENT"
            if api_trigger
            else ("CLAVIER" if key == 32 else "SIGNE V")
        )
        print(f"{source} -> NOUVELLE PHOTO")
        state = "countdown"

    if state != "countdown":
      display = draw_gesture_overlay(
          frame.copy(),
          CAMERA_WIDTH,
          CAMERA_HEIGHT,
          gesture_status,
          gesture_progress,
          thumbs_detected,
          victory_detected,
      )
      cv2.imshow("Webcam", display)
      if current_original_img is not None:
        cv2.imshow("Photo Originale", current_original_img)
      if current_display_img is not None:
        cv2.imshow("Image StableDiffusion", current_display_img)

    if key == ord("q"):
      break

  cap.release()
  cv2.destroyAllWindows()


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Photobooth IA + API Agent")
  parser.add_argument(
      "--device", "-d", default="auto", help="Camera index ou 'auto'"
  )
  parser.add_argument(
      "--no-print", action="store_true", help="Mode simulation sans impression"
  )
  parser.add_argument(
      "--images", "-n", type=int, default=1, help="Nombre d'images IA générées"
  )
  args = parser.parse_args()

  main(args.device, args.no_print, args.images)
