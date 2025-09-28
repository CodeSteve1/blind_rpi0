# main_app.py

import cv2
import time
import threading
import requests
import os
import json
import socket
import queue
import speech_recognition as sr
from flask import Flask, jsonify
import subprocess

# ---------------- Bluetooth Setup ----------------
MAC = "AC:80:0A:4C:1F:9F"
BT_SINK_NAME = "bluez_sink.AC_80_0A_4C_1F_9F.headset_head_unit"

def connect_bt_headphones(mac=MAC, sink_name=BT_SINK_NAME, attempts=10):
    """Connect to Bluetooth headphones and wait until sink is available."""
    for _ in range(attempts):
        result = subprocess.run(
            ["bluetoothctl", "connect", mac],
            capture_output=True, text=True
        )
        if "Connection successful" in result.stdout:
            print("Bluetooth headphones connected.")
            break
        time.sleep(2)
    else:
        print("Failed to connect to Bluetooth headphones.")

    # Wait until PulseAudio sink is available
    while True:
        sinks = subprocess.run(
            ["pactl", "list", "short", "sinks"],
            capture_output=True, text=True
        ).stdout
        if sink_name in sinks:
            break
        print("Waiting for Bluetooth sink to appear...")
        time.sleep(2)

    # Set default sink
    subprocess.run(["pactl", "set-default-sink", sink_name])
    print("Bluetooth sink set as default.")

connect_bt_headphones()

# ---------------- Text-to-Speech Setup ----------------
speech_queue = queue.Queue()

def _speak_worker():
    while True:
        try:
            text = speech_queue.get(block=True)

            # Resume sink (unsuspend)
            subprocess.run(
                ["pactl", "suspend-sink", BT_SINK_NAME, "0"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )

            print(f"Speaking via espeak on {BT_SINK_NAME}: '{text}'")
            subprocess.run(
                ['espeak', '-a', '200', '-s', '170', text],
                env={**os.environ, "PULSE_SINK": BT_SINK_NAME},
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )

            speech_queue.task_done()
        except Exception as e:
            print(f"Error in TTS worker: {e}")
            time.sleep(2)

def speak(text):
    """Queues text to be spoken by the TTS worker."""
    speech_queue.put(text)
    print(f"Queued for speech: '{text}'")

# ---------------- Configuration ----------------
INFERENCE_SERVER_IP = "10.228.148.5"
INFERENCE_SERVER_URL = f"http://app.stevesam.net"
VIDEO_SOURCE = 0     #'http://10.57.80.251:5000/video_feed'

# ---------------- Remote AI Functions ----------------
def capture_and_send_image(endpoint_url):
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print(f"Error: Could not open video source at {VIDEO_SOURCE}.")
        speak("Could not open the video source.")
        return None
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        print("Failed to capture image from stream.")
        speak("I failed to capture an image.")
        return None
    is_success, img_encoded = cv2.imencode('.jpg', frame)
    if not is_success:
        print("Failed to encode image to JPEG.")
        speak("There was an error processing the image.")
        return None
    image_bytes = img_encoded.tobytes()
    try:
        print(f"Sending image to AI server at {endpoint_url}...")
        files = {'file': ('image.jpg', image_bytes, 'image/jpeg')}
        response = requests.post(endpoint_url, files=files, timeout=20)
        if response.status_code == 200:
            return response.json()
        else:
            speak(f"The AI server returned an error.")
            print(f"Server returned status code {response.status_code}")
            return None
    except requests.exceptions.RequestException as e:
        speak("I could not connect to the AI server.")
        print(f"Connection failed: {e}")
        return None

def Normal_coco_inference():
    print("\n>>> Starting: Remote Object Count <<<")
    response_data = capture_and_send_image(f"{INFERENCE_SERVER_URL}/predict/objects")
    if response_data and response_data.get('status') == 'success':
        counts = response_data.get('counts', {})
        summary = ", ".join([f"{count} {obj}" for obj, count in counts.items()])
        summary_text = f"I see {summary if summary else 'no objects in the scene'}."
        print(f"--- Summary: {summary_text}")
        speak(summary_text)
    else:
        print("--- Task failed: Normal_coco_inference")

def Find_deg_of_all_objs():
    print("\n>>> Starting: Remote Find Object Angles <<<")
    response_data = capture_and_send_image(f"{INFERENCE_SERVER_URL}/predict/angles")
    if response_data and response_data.get('status') == 'success':
        confirmed_objects = response_data.get('objects', [])
        summary_items = [f"{item['object']} at {item['angle']} degrees" for item in confirmed_objects]
        summary = ", ".join(summary_items)
        summary_text = f"I found {summary if summary else 'no objects to locate'}."
        print(f"\n--- Summary: {summary_text}")
        speak(summary_text)
    else:
        print("--- Task failed: Find_deg_of_all_objs")

def depth_model_test():
    print("\n>>> Starting: Remote Depth Model Test <<<")
    response_data = capture_and_send_image(f"{INFERENCE_SERVER_URL}/predict/depth")
    if response_data and response_data.get('status') == 'success':
        depth = response_data.get('center_point_depth_meters', 'an unknown distance')
        summary_text = f"The object in the center is about {depth} meters away."
        print(f"--- Summary: {summary_text}")
        speak(summary_text)
    else:
        print("--- Task failed: depth_model_test")

def Currency_detection():
    print("\n>>> Starting: Remote Currency Detection <<<")
    response_data = capture_and_send_image(f"{INFERENCE_SERVER_URL}/predict/currency")
    if response_data and response_data.get('status') == 'success':
        counts = response_data.get('counts', {})
        summary = ", ".join([f"{count} {obj}" for obj, count in counts.items()])
        summary_text = f"I detected {summary if summary else 'no currency notes'}."
        print(f"--- Summary: {summary_text}")
        speak(summary_text)
    else:
        print("--- Task failed: Currency_detection")

def information_retrieval(query):
    print(f"\n>>> Remote Info Retrieval for query: '{query}' <<<")
    speak(f"Getting information about {query}.")
    try:
        response = requests.post(f"{INFERENCE_SERVER_URL}/predict/information", json={'text': query}, timeout=30)
        if response.status_code == 200:
            response_data = response.json()
            if response_data.get('status') == 'success':
                answer = response_data.get('answer', 'I could not find an answer.')
                print(f"Response: {answer}")
                speak(answer)
            else:
                speak("I had trouble getting that information from the server.")
        else:
            speak("The AI server returned an error for the request.")
    except requests.exceptions.RequestException as e:
        speak("I could not connect to the AI server for that information.")
        print(f"Error: {e}")

# ---------------- Voice Command ----------------
def get_intent_from_remote_ollama(text):
    try:
        response = requests.post(f"{INFERENCE_SERVER_URL}/predict/intent", json={'text': text}, timeout=10)
        if response.status_code == 200:
            response_data = response.json()
            if response_data.get('status') == 'success':
                intent = response_data.get('intent', 'unknown')
                print(f"Intent: '{intent}'")
                return intent
        return "unknown"
    except requests.exceptions.RequestException as e:
        print(f"Cannot connect for intent prediction: {e}")
        return "unknown"

def process_voice_command():
    speak("Please state your command now.")
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("\nListening for a command...")
        r.pause_threshold = 1.0; r.adjust_for_ambient_noise(source)
        try:
            audio = r.listen(source, timeout=7, phrase_time_limit=10)
        except sr.WaitTimeoutError:
            print("Listening timed out."); speak("I didn't hear anything."); return

    try:
        text = r.recognize_google(audio)
        print(f"You said: {text}")
        intent = get_intent_from_remote_ollama(text)

        VISION_TASK_MAP = {
            'object_counting': ("General Object Counting", Normal_coco_inference),
            'angle_finding': ("Find Object Angles", Find_deg_of_all_objs),
            'currency_detection': ("Currency Detection", Currency_detection),
            'depth_prediction': ("Depth Prediction", depth_model_test)
        }

        if intent == 'information':
            threading.Thread(target=information_retrieval, args=(text,), daemon=True).start()
        elif intent in VISION_TASK_MAP:
            task_name, function_to_run = VISION_TASK_MAP[intent]
            print(f"Intent detected: '{intent}'. Queuing task.")
            speak(f"Okay, starting {task_name}.")
            with task_lock:
                task_queue.clear(); task_queue.append((task_name, function_to_run))
            new_task_event.set()
        else:
            speak("Sorry, I didn't understand that command.")
    except sr.UnknownValueError: speak("Sorry, I could not understand what you said.")
    except sr.RequestError: speak("Sorry, my speech service is down.")
    except Exception as e:
        print(f"Error in voice processing: {e}"); speak("An unexpected error occurred.")

# ---------------- Task Management ----------------
task_queue = []; task_lock = threading.Lock(); new_task_event = threading.Event()

def inference_worker():
    while True:
        new_task_event.wait(); new_task_event.clear()
        with task_lock:
            if not task_queue: continue
            task_name, function_to_run = task_queue.pop(0)
        try:
            print(f"\nRunning task: '{task_name}'")
            function_to_run()
        except Exception as e:
            print(f"Error in task '{task_name}': {e}")
            speak(f"An error occurred in the {task_name} task.")

# ---------------- Flask API ----------------
app = Flask(__name__)
KEY_TASK_MAP = {
    '1': ("General Object Counting", Normal_coco_inference),
    '2': ("Find Object Angles", Find_deg_of_all_objs),
    '3': ("Currency Detection", Currency_detection),
    '4': ("Activate Voice Command", process_voice_command),
    'A': ("Depth Prediction", depth_model_test)
}
@app.route('/run_task/<key>', methods=['GET'])
def run_task(key):
    if key in KEY_TASK_MAP:
        task_name, function_to_run = KEY_TASK_MAP[key]
        print(f"\nReceived request for key '{key}'. Task: '{task_name}'")
        if key == '4':
            threading.Thread(target=process_voice_command, daemon=True).start()
        else:
            speak(f"Activating {task_name}.")
            with task_lock:
                task_queue.clear(); task_queue.append((task_name, function_to_run))
            new_task_event.set()
        return jsonify({"status": "success", "message": f"Task '{task_name}' initiated."}), 200
    else:
        speak("Invalid key received.")
        return jsonify({"status": "error", "message": "Invalid key."}), 404

def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('10.255.255.255', 1)); IP = s.getsockname()[0]
    except Exception: IP = '127.0.0.1'
    finally: s.close()
    return IP

# ---------------- Main ----------------
if __name__ == "__main__":
    threading.Thread(target=_speak_worker, daemon=True).start()
    threading.Thread(target=inference_worker, daemon=True).start()

    local_ip = get_local_ip()
    print("---------------------------------------------------------")
    print(f"MAIN APP SERVER IS RUNNING ON IP: {local_ip}")
    print("This is the IP your ESP32 should connect to.")
    print("---")
    print(f"This app is configured to connect to the AI Inference Server at: {INFERENCE_SERVER_IP}")
    print("---------------------------------------------------------")
    speak("System initialized and server is running.")

    app.run(host='0.0.0.0', port=5001)
