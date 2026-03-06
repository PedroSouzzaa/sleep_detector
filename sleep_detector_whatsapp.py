"""
DETECTOR DE SONO + ALERTA WHATSAPP
Rodando em segundo plano. Envia alerta via WhatsApp quando detecta sono.
VS Code + Anaconda Navigator
"""

import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance
from collections import deque
import time
import os
import json
import logging
import signal
import sys
from datetime import datetime

# -------------------------------------------------
# CARREGA CONFIGURAÇÕES
# -------------------------------------------------
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")

try:
    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)
except FileNotFoundError:
    print("[ERRO] Arquivo config.json NÃO ENCONTRADO! Crie-o seguindo as instruções.")
    sys.exit(1)

RECIPIENTS         = config["whatsapp_recipients"]
ALERT_COOLDOWN_MIN  = config["alert_cooldown_minutes"] * 60   # converte para segundos
MESSAGE_TEMPLATE    = config["message_template"]

# Último timestamp em que um alerta foi enviado
last_alert_time = 0

# -------------------------------------------------
# CONFIGURAÇÃO DO LOGGER
# -------------------------------------------------
LOG_FILE = os.path.join(os.path.dirname(__file__), "sleep_detector.log")
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logging.info("=" * 60)
logging.info("DETECTOR DE SONO + WHATSAPP INICIADO")


# -------------------------------------------------
# BAIXAR MODELO (se necessário)
# -------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "face_landmarker.task")
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

if not os.path.exists(MODEL_PATH):
    try:
        import urllib.request
        logging.info("[INFO] Baixando modelo face_landmarker.task (~30MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        logging.info("[INFO] Modelo baixado com sucesso.")
    except Exception as e:
        logging.error(f"FALHA AO BAIXAR MODELO: {e}")
        sys.exit(1)


# -------------------------------------------------
# CONFIGURAÇÕES DO DETECTOR
# -------------------------------------------------
EAR_LIMIAR          = 0.22
EAR_FRAMES_ALERTA   = 20
EAR_FRAMES_DORMINDO = 50

MAR_LIMIAR          = 0.60
MAR_FRAMES_BOCEJO   = 15

CABECA_LIMIAR_GRAUS = 25
CABECA_FRAMES       = 20

CAMERA_INDEX        = 0          # Altere para 1,2,3... se sua câmera não for a padrão
FPS_TARGET          = 10


# -------------------------------------------------
# ÍNDICES FaceMesh
# -------------------------------------------------
OLHO_ESQ = [362, 385, 387, 263, 373, 380]
OLHO_DIR = [33, 160, 158, 133, 153, 144]
BOCA     = [61, 291, 39, 181, 0, 17, 269, 405]
NARIZ    = 1
MENTO    = 152
TESTA    = 10


# -------------------------------------------------
# FUNÇÕES DE CÁLCULO (idênticas ao original)
# -------------------------------------------------
def obter_ponto(lm, idx, w, h):
    return int(lm[idx].x * w), int(lm[idx].y * h)

def calcular_EAR(lm, indices, w, h):
    pts = [obter_ponto(lm, i, w, h) for i in indices]
    A = distance.euclidean(pts[1], pts[5])
    B = distance.euclidean(pts[2], pts[4])
    C = distance.euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C)

def calcular_MAR(lm, indices, w, h):
    pts = [obter_ponto(lm, i, w, h) for i in indices]
    A = distance.euclidean(pts[2], pts[6])
    B = distance.euclidean(pts[3], pts[7])
    C = distance.euclidean(pts[4], pts[5])
    D = distance.euclidean(pts[0], pts[1])
    return (A + B + C) / (2.0 * D)

def calcular_inclinacao_cabeca(lm, w, h):
    nariz = obter_ponto(lm, NARIZ, w, h)
    mento = obter_ponto(lm, MENTO, w, h)
    testa = obter_ponto(lm, TESTA, w, h)
    dy = mento[1] - testa[1]
    dx = mento[0] - testa[0]
    angulo = np.degrees(np.arctan2(dx, dy))
    return angulo, nariz, mento


# -------------------------------------------------
# ENVIO DE ALERTA VIA WHATSAPP (USANDO TWILIO)
# -------------------------------------------------
from twilio.rest import Client

# ⭐⭐ SUBSTITUA PELOS DADOS DA SUA CONTA TWILIO ⭐⭐
TWILIO_ACCOUNT_SID = "AC41d2f447639c5f6d74b5f951f3d37f45"      # do painel do Twilio
TWILIO_AUTH_TOKEN  = "72bc2a840fe6280eaf3dd96f1a9a3304"                         # do painel do Twilio
TWILIO_WHATSAPP_NUMBER = "+13609269838"                         # Número sandbox do Twilio

twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)

def send_whatsapp_alert():
    """Envia a mensagem para TODOS os números na lista RECIPIENTS."""
    global last_alert_time
    
    now = time.time()
    # Respeita o cooldown
    if now - last_alert_time < ALERT_COOLDOWN_MIN:
        logging.info(f"Cooldown ativo. Próx. alerta só após {ALERT_COOLDOWN_MIN/60} min.")
        return

    logging.info(f"🚨 ENVIANDO ALERTA WHATSAPP para {len(RECIPIENTS)} contatos...")
    
    for number in RECIPIENTS:
        try:
            message = twilio_client.messages.create(
                from_=f"whatsapp:{TWILIO_WHATSAPP_NUMBER}",
                body=MESSAGE_TEMPLATE,
                to=f"whatsapp:{number}"
            )
            logging.info(f"✅ Alerta enviado para {number} — SID: {message.sid}")
        except Exception as e:
            logging.error(f"❌ FALHA ao enviar para {number}: {str(e)}")
    
    last_alert_time = now


# -------------------------------------------------
# MAIN — RODA EM SEGUNDO PLANO
# -------------------------------------------------
def main():
    global last_alert_time
    last_alert_time = 0
    
    logging.info("[INFO] Inicializando câmera...")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        logging.error("[ERRO CRÍTICO] Não foi possível abrir a câmera. Verifique CAMERA_INDEX.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Inicializa MediaPipe Tasks API
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

    options = FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
    )
    detector = FaceLandmarker.create_from_options(options)

    cont_olho     = 0
    cont_bocejo   = 0
    cont_cabeca   = 0
    historico_ear = deque(maxlen=30)
    ultimo_log    = time.time()

    # ⭐⭐ CONTROLE DE MUDANÇA DE ESTADO ⭐⭐
    estado_anterior = None

    logging.info("[INFO] Detector rodando em segundo plano. Para parar: Ctrl+C")

    # ---------- TRATAMENTO DE SINAIS ----------
    def sair(sig, frame):
        logging.info("[INFO] Sinal de interrupção recebido. Finalizando...")
        cap.release()
        detector.close()
        logging.info("[INFO] Serviço ENCERRADO.")
        sys.exit(0)
    signal.signal(signal.SIGINT, sair)
    signal.signal(signal.SIGTERM, sair)
    # ------------------------------------------

    while True:
        start_time = time.time()
        ret, frame = cap.read()
        if not ret:
            logging.warning("[WARN] Frame não capturado. Reiniciando câmera...")
            time.sleep(2)
            cap.release()
            cap = cv2.VideoCapture(CAMERA_INDEX)
            continue

        frame = cv2.flip(frame, 1)  # Espelha imagem
        h, w = frame.shape[:2]

        # Converte para MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        resultado = detector.detect(mp_image)

        ear = mar = angulo = 0.0
        estado = "SEM ROSTO"

        if resultado.face_landmarks:
            lm = resultado.face_landmarks[0]

            # Cálculo das métricas
            ear = (calcular_EAR(lm, OLHO_ESQ, w, h) + 
                   calcular_EAR(lm, OLHO_DIR, w, h)) / 2.0
            
            mar = calcular_MAR(lm, BOCA, w, h)
            angulo, _, _ = calcular_inclinacao_cabeca(lm, w, h)

            historico_ear.append(ear)
            ear_suavizado = np.mean(historico_ear)

            # Contadores
            cont_olho   = cont_olho + 1 if ear_suavizado < EAR_LIMIAR else max(0, cont_olho - 1)
            cont_bocejo  = cont_bocejo + 1 if mar > MAR_LIMIAR else max(0, cont_bocejo - 1)
            cont_cabeca = cont_cabeca + 1 if abs(angulo) > CABECA_LIMIAR_GRAUS else 0

            # Define estado
            if cont_olho >= EAR_FRAMES_DORMINDO:
                estado = "DORMINDO"
            elif cont_olho >= EAR_FRAMES_ALERTA:
                estado = "ALERTA"
            elif cont_bocejo >= MAR_FRAMES_BOCEJO:
                estado = "BOCEJO"
            elif cont_cabeca >= CABECA_FRAMES:
                estado = "CABECA_INCLINADA"
            else:
                estado = "ACORDADO"

        else:
            # Se não detectar rosto, zera contadores gradualmente
            cont_olho   = max(0, cont_olho - 1)
            cont_bocejo = max(0, cont_bocejo - 1)
            cont_cabeca = max(0, cont_cabeca - 1)
            estado = "SEM ROSTO"

        # ⭐⭐ ENVIA ALERTA APENAS QUANDO O ESTADO MUDA PARA "DORMINDO" ⭐⭐
        if estado == "DORMINDO" and estado_anterior != "ACORDADO":
            logging.warning("🚨 ESTADO MUDOU PARA DORMINDO! Enviando alerta...")
            send_whatsapp_alert()
        
        estado_anterior = estado

        # LOG a cada 10 segundos
        now = time.time()
        if now - ultimo_log >= 10:
            logging.info(
                f"ESTADO={estado} | "
                f"EAR={ear:.3f} | MAR={mar:.3f} | ÂNGULO={angulo:.1f}° | "
                f"O={cont_olho}f  B={cont_bocejo}f  C={cont_cabeca}f"
            )
            ultimo_log = now

        # Controle de FPS
        elapsed = time.time() - start_time
        sleep_time = max(0, (1.0 / FPS_TARGET) - elapsed)
        time.sleep(sleep_time)


if __name__ == "__main__":
    main()