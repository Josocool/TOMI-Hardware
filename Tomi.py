import ctypes
ctypes.CDLL("/lib/aarch64-linux-gnu/libX11.so.6").XInitThreads()


import pygame
import sys
import time
import numpy as np
from picamera2 import Picamera2
import cv2
import threading
from simple_pid import PID
import serial
import os
import sounddevice as sd
import TOMI.client.audio as tomi_audio

# ----------- Config ---------------
SERIAL_PORT = '/dev/ttyUSB0'
CAMERA_RESOLUTION = (480, 320)
SCREEN_RESOLUTION = (480, 320)
DEAD_ZONE_X = 15
DEAD_ZONE_Y = 15
FACE_LOCK_DURATION = 2
FACE_MISSING_TIMEOUT = 4
BOYA_DELAY = 1.0

# ----------- Pygame & Display Setup ---------------
pygame.init()
screen = pygame.display.set_mode(SCREEN_RESOLUTION, pygame.FULLSCREEN)
pygame.display.set_caption("Robot Face")

BLUE = (0, 191, 255)
BLACK = (0, 0, 0)
LIGHT_BLUE = (135, 206, 250)
LEFT_EYE_CENTER = (int(CAMERA_RESOLUTION[0]*0.25), int(CAMERA_RESOLUTION[1]*0.31))
RIGHT_EYE_CENTER = (int(CAMERA_RESOLUTION[0]*0.75), int(CAMERA_RESOLUTION[1]*0.31))
EYE_RADIUS = 100
MOUTH_WIDTH = 150
MOUTH_HEIGHT = 20
MOUTH_X = (CAMERA_RESOLUTION[0] - MOUTH_WIDTH) // 2 - 5
MOUTH_Y = int(CAMERA_RESOLUTION[1]*0.78)

show_robot_face = False
eye_open = True

# ----------- วาดหน้าหุ่นยนต์ ---------------
def draw_mouth(speaking=False, height=MOUTH_HEIGHT):
    pygame.draw.rect(screen, LIGHT_BLUE, (MOUTH_X, MOUTH_Y, MOUTH_WIDTH, height))

def draw_face(speaking=False, mouth_height=MOUTH_HEIGHT):
    screen.fill(BLACK)
    color = BLUE if eye_open else BLACK
    pygame.draw.circle(screen, color, LEFT_EYE_CENTER, EYE_RADIUS)
    pygame.draw.circle(screen, color, RIGHT_EYE_CENTER, EYE_RADIUS)
    draw_mouth(speaking, mouth_height)
    pygame.display.flip()

def draw_camera_frame(frame):
    # แสดงภาพจากกล้อง (RGB888)
    surf = pygame.surfarray.make_surface(frame.swapaxes(0,1))
    screen.blit(surf, (0, 0))
    pygame.display.flip()

# -------------- เสียง --------------------
def audio_callback(indata, frames, time_data, status):
    global eye_open
    if not show_robot_face:
        return
    volume = np.linalg.norm(indata) * 40
    mouth_height = min(MOUTH_HEIGHT + int(volume // 5), 100)
    draw_face(speaking=True, mouth_height=mouth_height)

# ----------- GUI / ตากระพริบ / เสียง ---------------
def gui_loop():
    global eye_open, show_robot_face
    last_blink = time.time()
    blink_interval = 1.0

    with sd.InputStream(callback=audio_callback, channels=1, samplerate=16000):
        while True:
            if show_robot_face:
                for event in pygame.event.get():
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                        pygame.quit()
                        sys.exit()
                if time.time() - last_blink > blink_interval:
                    eye_open = not eye_open
                    last_blink = time.time()
                    draw_face()
                time.sleep(0.05)
            else:
                time.sleep(0.1)

# ----------- Face Tracking ---------------
def face_tracking_loop(ser):
    global show_robot_face

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    picam2 = Picamera2()
    config = picam2.create_preview_configuration(main={"format": "RGB888", "size": CAMERA_RESOLUTION})
    picam2.configure(config)
    picam2.start()
    time.sleep(2)

    pid_x = PID(0.035, 0.005, 0.04)
    pid_x.output_limits = (-4, 4)

    pid_y = PID(0.06, 0.01, 0.0016)
    pid_y.output_limits = (-2, 2)

    servo_x = 130
    servo_y = 90

    last_seen = time.time()
    face_lock_start = None

    boya_rotate_angle = 0
    boya_last_rotate = time.time()

    while True:
        if show_robot_face:
            time.sleep(0.05)
            continue

        frame = picam2.capture_array()  # numpy RGB888

        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        if len(faces) > 0:
            (x, y, w, h) = faces[0]
            cx = x + w // 2
            cy = y + h // 2
            frame_cx = gray.shape[1] // 2
            frame_cy = gray.shape[0] // 2

            error_x = cx - frame_cx
            error_y = frame_cy - cy

            if abs(error_x) > DEAD_ZONE_X:
                adj_x = int(pid_x(error_x))
                servo_x = max(80, min(180, servo_x + adj_x))
                ser.write(f"SERVOX:{servo_x}\n".encode())

            if abs(error_y) > DEAD_ZONE_Y:
                adj_y = int(pid_y(error_y))
                target_y = max(60, min(130, servo_y + adj_y))
                step = 1 if target_y > servo_y else -1
                for pos in range(servo_y, target_y + step, step):
                    ser.write(f"SERVOY:{pos}\n".encode())
                    time.sleep(0.005)
                servo_y = target_y

            draw_camera_frame(frame)
            last_seen = time.time()

            if abs(error_x) < DEAD_ZONE_X and abs(error_y) < DEAD_ZONE_Y:
                if face_lock_start is None:
                    face_lock_start = time.time()
                elif time.time() - face_lock_start > FACE_LOCK_DURATION:
                    show_robot_face = True
                    draw_face()
                    ser.write("MODE:FACE\n".encode())
                    start_conversation()
            else:
                face_lock_start = None

        else:
            draw_camera_frame(frame)

            if time.time() - last_seen > FACE_MISSING_TIMEOUT:
                if time.time() - boya_last_rotate >= BOYA_DELAY:
                    boya_rotate_angle += 10
                    if boya_rotate_angle > 180:
                        boya_rotate_angle = 80
                    ser.write(f"SERVOX:{boya_rotate_angle}\n".encode())
                    boya_last_rotate = time.time()
                ser.write("MODE:SOUND\n".encode())
            else:
                boya_rotate_angle = servo_x

        time.sleep(0.05)
        
def start_conversation():
    '''hostname, port = tomi_audio.get_config("https://serve-config-latest.onrender.com/get-config") '''
    hostname = "0.tcp.ap.ngrok.io"
    port =  17126
    if hostname != None and port != None:
        tomi_audio.MicRecorder().start()
        tomi_audio.AudioStreamer(hostname=hostname, port=port).start()
    

# ----------- Main ---------------
if __name__ == "__main__":

    try:
        ser = serial.Serial(SERIAL_PORT, 9600, timeout=1)
        time.sleep(2)

        # show_robot_face = True  # Test Gui Benefit

        thread_gui = threading.Thread(target=gui_loop, daemon=True)
        thread_face = threading.Thread(target=face_tracking_loop, args=(ser,), daemon=True)
        thread_gui.start()
        thread_face.start()

        while True:
            time.sleep(1)

    except Exception as e:
        print("❌ Error:", e)
        pygame.quit()
        sys.exit()
