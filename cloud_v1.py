# main_app.py
# RUN THIS ON YOUR "USER-FACING" COMPUTER (THE ONE WITH THE CAMERA)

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
import subprocess # <-- ADDED for direct command-line calls

MAC = "AC:80:0A:4C:1F:9F"

for _ in range(10):  # 10 attempts
    result = subprocess.run(
        ["bluetoothctl", "connect", MAC],
        capture_output=True,
        text=True
    )
    if "Connection successful" in result.stdout:
        break
    time.sleep(2)


# --- Configuration ---
# ##########################################################################
# IMPORTANT: CHANGE THIS to the IP address of the PC running inference_server.py
INFERENCE_SERVER_IP = "10.228.148.5" # <-- Set to your Wi-Fi IP from ipconfig
# ##########################################################################
INFERENCE_SERVER_URL = f"http://app.stevesam.net"

VIDEO_SOURCE = 'http://10.228.148.251:5000/video_feed'
# To use a local webcam, change the line above to: VIDEO_SOURCE = 0

# --- Text-to-Speech (TTS) Engine Setup ---
# We are no longer using pyttsx3, so its setup is removed.
speech_queue = queue.Queue()

def _speak_worker():
    """
    A long-running worker that processes speech requests from a queue.
    This version calls the 'espeak' command-line tool directly, which is
    more reliable on Linux than using pyttsx3.
    """
    while True:
        try:
            text = speech_queue.get(block=True)
            print(f"Speaking via espeak: '{text}'")
            # Construct the command to be run in the terminal
            command = ['espeak', '-a', '200', '-s', '170', text]
            # Run the command and wait for it to complete
            subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            speech_queue.task_done()
        except FileNotFoundError:
            print("ERROR: 'espeak' command not found. Please install it with 'sudo apt-get install espeak-ng'")
            # To prevent constant errors, we'll stop trying if espeak isn't found.
            time.sleep(5) 
        except Exception as e:
            print(f"Error in speech worker thread: {e}")

def speak(text):
    """Queues text to be spoken by the dedicated TTS worker thread."""
    speech_queue.put(text)
    print(f"Queued for speech: '{text}'")

# --- Remote AI Task Functions ---

def capture_and_send_image(endpoint_url):
    """Captures a single image locally and sends it to a remote server endpoint for processing."""
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print(f"Error: Could not open video source at {VIDEO_SOURCE}.")
        speak("Could not open the video source.")
        return None

    print("Capturing a single image from the local stream...")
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
            print(f"Error: Server returned status code {response.status_code}")
            print("Server response:", response.text)
            return None
    except requests.exceptions.RequestException as e:
        speak("I could not connect to the AI server.")
        print(f"Error: Connection to {endpoint_url} failed. Is the server running? Details: {e}")
        return None

def Normal_coco_inference():
    """Performs object inference by calling the remote server."""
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
    """Finds object angles by calling the remote server."""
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
    """Gets a depth prediction from the remote server."""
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
    """Detects currency by calling the remote server."""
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
    """Sends a general query to the REMOTE server for a conversational response."""
    print(f"\n>>> Starting: Remote Information Retrieval for query: '{query}' <<<")
    speak(f"Getting information about {query}.")
    try:
        response = requests.post(f"{INFERENCE_SERVER_URL}/predict/information", json={'text': query}, timeout=30)
        if response.status_code == 200:
            response_data = response.json()
            if response_data.get('status') == 'success':
                answer = response_data.get('answer', 'I could not find an answer.')
                print(f"Ollama Information Response (from server): {answer}")
                speak(answer)
            else:
                speak("I had trouble getting that information from the server.")
        else:
            speak("The AI server returned an error for the information request.")
    except requests.exceptions.RequestException as e:
        speak("I could not connect to the AI server for that information.")
        print(f"An error occurred during remote information retrieval: {e}")

# --- Voice Command and LLM Communication ---

def get_intent_from_remote_ollama(text):
    """Sends text to the REMOTE server to determine the user's intent."""
    print(f"Sending text to remote server for intent analysis: '{text}'")
    try:
        response = requests.post(f"{INFERENCE_SERVER_URL}/predict/intent", json={'text': text}, timeout=10)
        if response.status_code == 200:
            response_data = response.json()
            if response_data.get('status') == 'success':
                intent = response_data.get('intent', 'unknown')
                print(f"Received intent from server: '{intent}'")
                return intent
        print(f"Server returned an error or failed to determine intent.")
        return "unknown"
    except requests.exceptions.RequestException as e:
        print(f"Could not connect to server for intent prediction: {e}")
        return "unknown"

def process_voice_command():
    """Listens for a voice command, determines intent via the remote server, and executes the task."""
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
        print("Recognizing..."); text = r.recognize_google(audio)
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
        print(f"An error occurred during voice processing: {e}"); speak("An unexpected error occurred.")

# --- Task Management & Local Web Server ---
task_queue = []; task_lock = threading.Lock(); new_task_event = threading.Event()

def inference_worker():
    """Background worker to execute queued tasks one by one."""
    while True:
        new_task_event.wait(); new_task_event.clear()
        with task_lock:
            if not task_queue: continue
            task_name, function_to_run = task_queue.pop(0)
        try:
            print(f"\nWorker thread is running task: '{task_name}'")
            function_to_run()
        except Exception as e:
            print(f"An error occurred while running task '{task_name}': {e}")
            speak(f"An error occurred in the {task_name} task.")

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
    """API endpoint to trigger a task from an ESP32 button press."""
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
    """Finds the local IP address of this machine to display it."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('10.255.255.255', 1)); IP = s.getsockname()[0]
    except Exception: IP = '127.0.0.1'
    finally: s.close()
    return IP

if __name__ == "__main__":
    # Remove the pyttsx3 import from the top
    # The speak worker will now use subprocess
    threading.Thread(target=_speak_worker, daemon=True).start()
    threading.Thread(target=inference_worker, daemon=True).start()
    local_ip = get_local_ip()
    print("---------------------------------------------------------")
    print(f"MAIN APP SERVER IS RUNNING ON IP: {local_ip}")
    print("This is the IP your ESP32 should connect to.")
    print("---")
    print(f"This app is configured to connect to the AI Inference Server at: {INFERENCE_SERVER_IP}")
    print("If that is incorrect, please edit the INFERENCE_SERVER_IP variable in this script.")
    print("---------------------------------------------------------")
    speak("System initialized and server is running.")
    app.run(host='0.0.0.0', port=5001)

