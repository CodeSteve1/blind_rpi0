import cv2
import time
import threading
import requests
import os
import json
import socket
import queue
import speech_recognition as sr
from flask import Flask, jsonify, request
import subprocess
from shapely.geometry import Point, LineString
from datetime import datetime, timedelta
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderUnavailable

# ---------------- Bluetooth Setup ----------------
MAC = "AC:80:0A:4C:1F:9F"
BT_SINK_NAME = "bluez_sink.AC_80_0A_4C_1F_9F.headset_head_unit"
BT_CARD_NAME = f"bluez_card.{MAC.replace(':', '_')}"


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

    while True:
        sinks = subprocess.run(
            ["pactl", "list", "short", "sinks"],
            capture_output=True, text=True
        ).stdout
        if sink_name in sinks:
            break
        print("Waiting for Bluetooth sink to appear...")
        time.sleep(2)

    subprocess.run(["pactl", "set-default-sink", sink_name])
    print("Bluetooth sink set as default.")

# connect_bt_headphones()

# ---------------- Text-to-Speech Setup ----------------
speech_queue = queue.Queue()
current_speech_process = None
speech_process_lock = threading.Lock()

def _speak_worker():
    global current_speech_process
    while True:
        try:
            text = speech_queue.get(block=True)
            if text is None: break

            subprocess.run(
                ["pactl", "suspend-sink", BT_SINK_NAME, "0"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )

            print(f"Speaking via espeak on {BT_SINK_NAME}: '{text}'")
            
            process = subprocess.Popen(
                ['espeak', '-a', '200', '-s', '170', text],
                env={**os.environ, "PULSE_SINK": BT_SINK_NAME},
                stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )

            with speech_process_lock:
                current_speech_process = process
            
            process.wait()

            with speech_process_lock:
                current_speech_process = None

            speech_queue.task_done()
        except Exception as e:
            print(f"Error in TTS worker: {e}")
            with speech_process_lock:
                current_speech_process = None
            time.sleep(2)

def speak(text):
    speech_queue.put(text)
    print(f"Queued for speech: '{text}'")

def cancel_all_speech():
    global current_speech_process
    print("\n--- IMMEDIATE SPEECH CANCELLATION REQUESTED ---")
    with speech_process_lock:
        if current_speech_process:
            print("--- Killing active espeak process ---")
            current_speech_process.kill()
            current_speech_process = None
    
    with speech_queue.mutex:
        speech_queue.queue.clear()
    print("--- Speech queue cleared ---")

# ---------------- Configuration ----------------
INFERENCE_SERVER_IP = "app.stevesam.net" # <-- IMPORTANT: Set this to your server's IP
INFERENCE_SERVER_URL = f"http://app.stevesam.net"
VIDEO_SOURCE = 0

ORS_API_KEY = "YOUR_OPENROUTESERVICE_API_KEY"
ROUTING_PROFILE = "foot-walking"
OFF_ROUTE_THRESHOLD_METERS = 30
SPEAK_INSTRUCTION_THRESHOLD_METERS = 15
GEO_USER_AGENT = "PythonConsoleNavigator/1.0"

current_lat = 13.0827
current_lon = 80.2707

# ---------------- Navigation Manager Class ----------------
class NavigationManager:
    def __init__(self, speak_function):
        self.speak = speak_function
        self.geolocator = Nominatim(user_agent=GEO_USER_AGENT)
        self.reset_state()

    def reset_state(self):
        self.current_route = None
        self.current_step_index = 0
        self.is_on_route = False
        self.last_recalculation_time = 0
        self.eta_display_str = ""
        self.destination_coords = None
        self.last_spoken_step_index = -1
        print("Navigation state has been reset.")

    def cancel_navigation(self):
        cancel_all_speech()
        if self.is_on_route:
            self.speak("Navigation cancelled.")
            self.reset_state()
        else:
            self.speak("No active route to cancel.")

    def start_navigation(self, destination_address, start_coords):
        cancel_all_speech()
        self.speak(f"Looking for {destination_address}.")
        coords = self._get_coords_from_address(destination_address)
        if coords:
            self._get_route(start_coords, coords)
        else:
            self.speak(f"Sorry, I could not find a location for {destination_address}.")

    def _get_coords_from_address(self, address):
        try:
            location = self.geolocator.geocode(address)
            if location:
                print(f"Found location: {location.address}")
                return (location.latitude, location.longitude)
            else:
                return None
        except (GeocoderTimedOut, GeocoderUnavailable) as e:
            print(f"Geocoding service error: {e}")
            return None

    def _get_turn_description(self, angle):
        if -15 <= angle <= 15: return "Continue straight"
        elif 15 < angle <= 60: return "Make a slight right turn"
        elif 60 < angle <= 120: return "Turn right"
        elif 120 < angle <= 165: return "Make a sharp right turn"
        elif -60 < angle < -15: return "Make a slight left turn"
        elif -120 < angle <= -60: return "Turn left"
        elif -165 < angle <= -120: return "Make a sharp left turn"
        elif abs(angle) > 165: return "Make a U-turn"
        return "Proceed"

    def _get_route(self, start_coords, end_coords):
        headers = {'Authorization': ORS_API_KEY}
        json_data = {'coordinates': [[start_coords[1], start_coords[0]], [end_coords[1], end_coords[0]]]}
        try:
            response = requests.post(
                f'https://api.openrouteservice.org/v2/directions/{ROUTING_PROFILE}/geojson',
                headers=headers, json=json_data, timeout=15)
            if response.status_code == 200:
                data = response.json()
                summary = data['features'][0]['properties']['summary']
                duration_s = summary['duration']
                eta_time = datetime.now() + timedelta(seconds=duration_s)
                self.eta_display_str = f"ETA: {eta_time:%I:%M %p}"
                route_geometry = [(c[1], c[0]) for c in data['features'][0]['geometry']['coordinates']]
                raw_steps = data['features'][0]['properties']['segments'][0]['steps']
                parsed_steps = []
                for step in raw_steps:
                    maneuver = step.get('maneuver', {})
                    angle = (maneuver.get('bearing_after', 0) - maneuver.get('bearing_before', 0) + 180) % 360 - 180
                    parsed_steps.append({
                        "instruction": step["instruction"], "distance": step["distance"],
                        "way_points": step["way_points"], "turn_angle": angle
                    })
                self.current_route = {"line": LineString(route_geometry), "path_coords": route_geometry, "steps": parsed_steps}
                self.current_step_index = 0
                self.destination_coords = end_coords
                self.is_on_route = True
                self.last_spoken_step_index = -1
                self.speak("Route found. Starting navigation.")
            else:
                self.speak("The routing service returned an error.")
                self.is_on_route = False
        except requests.RequestException:
            self.speak("I could not connect to the routing service.")
            self.is_on_route = False

    def update(self, lat, lon):
        if not self.current_route or not self.is_on_route:
            return

        current_point = Point(lat, lon)
        route_line = self.current_route["line"]
        closest_point_on_line = route_line.interpolate(route_line.project(current_point))
        distance_off_route_m = closest_point_on_line.distance(current_point) * 111000

        if distance_off_route_m > OFF_ROUTE_THRESHOLD_METERS:
            if time.time() - self.last_recalculation_time > 15:
                self.speak("Off route. Recalculating.")
                self._get_route((lat, lon), self.destination_coords)
                self.last_recalculation_time = time.time()
            return

        step = self.current_route["steps"][self.current_step_index]
        next_turn_waypoint_index = step["way_points"][1]
        next_turn_coords = self.current_route["path_coords"][next_turn_waypoint_index]
        distance_to_turn_m = current_point.distance(Point(next_turn_coords)) * 111000
        turn_description = self._get_turn_description(step["turn_angle"])

        if self.last_spoken_step_index != self.current_step_index:
            if "Continue" in turn_description:
                full_instruction = f"-> {step['instruction']}"
            else:
                full_instruction = f"-> {turn_description}, then {step['instruction'].lower()}"
            instruction_to_speak = f"{full_instruction.replace('-> ', '')}, in {distance_to_turn_m:.0f} meters"
            self.speak(instruction_to_speak)
            self.last_spoken_step_index = self.current_step_index

        if distance_to_turn_m < SPEAK_INSTRUCTION_THRESHOLD_METERS:
            if self.current_step_index >= len(self.current_route["steps"]) - 1:
                if distance_to_turn_m < 10 and self.last_spoken_step_index != "arrived":
                    self.speak("You have arrived at your destination.")
                    self.last_spoken_step_index = "arrived"
                    self.reset_state()
            else:
                self.current_step_index += 1

navigation_manager = NavigationManager(speak_function=speak)

# ---------------- Remote AI Functions ----------------
def capture_and_send_image(endpoint_url, task_name="default"):
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        speak("Could not open the video source.")
        return None
    
    ret, frame = cap.read()
    frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
   
    cap.release()

    if not ret or frame is None:
        speak("I failed to capture an image.")
        return None

    target_size = (640, 480)
    resized_frame = cv2.resize(frame, target_size)
    jpeg_quality = [int(cv2.IMWRITE_JPEG_QUALITY), 75]
    is_success, img_encoded = cv2.imencode('.jpg', resized_frame, jpeg_quality)
    
    if not is_success:
        speak("There was an error processing the image.")
        return None
        
    image_bytes = img_encoded.tobytes()
    
    if task_name == "detailed_scene_description":
        timeout_duration = 60
    elif task_name == "normal_scene_description":
        timeout_duration = 20
    else:
        timeout_duration = 20
            
    try:
        files = {'file': ('image.jpg', image_bytes, 'image/jpeg')}
        print(f"Sending request for '{task_name}' with a timeout of {timeout_duration}s...")
        response = requests.post(endpoint_url, files=files, timeout=timeout_duration)
        
        if response.status_code == 200:
            return response.json()
        else:
            speak(f"The AI server returned an error.")
            return None
    except requests.exceptions.Timeout:
        speak("The request to the AI server timed out.")
        return None
    except requests.exceptions.RequestException:
        speak("I could not connect to the AI server.")
        return None

def Normal_coco_inference():
    response_data = capture_and_send_image(f"{INFERENCE_SERVER_URL}/predict/objects")
    if response_data and response_data.get('status') == 'success':
        counts = response_data.get('counts', {})
        summary = ", ".join([f"{count} {obj}" for obj, count in counts.items()])
        speak(f"I see {summary if summary else 'no objects in the scene'}.")
    else:
        print("--- Task failed: Normal_coco_inference")

def Find_deg_of_all_objs():
    response_data = capture_and_send_image(f"{INFERENCE_SERVER_URL}/predict/angles")
    if response_data and response_data.get('status') == 'success':
        confirmed_objects = response_data.get('objects', [])
        summary_items = [f"{item['object']} at {item['angle']} degrees" for item in confirmed_objects]
        summary = ", ".join(summary_items)
        speak(f"I found {summary if summary else 'no objects to locate'}.")
    else:
        print("--- Task failed: Find_deg_of_all_objs")

def depth_model_test():
    response_data = capture_and_send_image(f"{INFERENCE_SERVER_URL}/predict/depth")
    if response_data and response_data.get('status') == 'success':
        speak(response_data.get('message', 'An unknown error occurred.'))
    else:
        print("--- Task failed: depth_model_test")

def Currency_detection():
    response_data = capture_and_send_image(f"{INFERENCE_SERVER_URL}/predict/currency")
    if response_data and response_data.get('status') == 'success':
        counts = response_data.get('counts', {})
        summary = ", ".join([f"{count} {obj}" for obj, count in counts.items()])
        speak(f"I detected {summary if summary else 'no currency notes'}.")
    else:
        print("--- Task failed: Currency_detection")

def get_normal_scene_description():
    response_data = capture_and_send_image(f"{INFERENCE_SERVER_URL}/predict/scene_description", task_name="normal_scene_description")
    if response_data and response_data.get('status') == 'success':
        description = response_data.get('description', 'Sorry, I could not generate a description.')
        speak(description)
    else:
        print("--- Task failed: get_normal_scene_description")

def get_detailed_scene_description():
    response_data = capture_and_send_image(f"{INFERENCE_SERVER_URL}/predict/detailed_scene_description", task_name="detailed_scene_description")
    if response_data and response_data.get('status') == 'success':
        description = response_data.get('description', 'Sorry, I could not generate a detailed description.')
        speak(description)
    else:
        print("--- Task failed: get_detailed_scene_description")

# <-- ADDED: New function for OCR -->
def read_text_with_ocr():
    """Captures an image, sends it for OCR, and speaks the result."""
    response_data = capture_and_send_image(f"{INFERENCE_SERVER_URL}/predict/ocr", task_name="ocr")
    if response_data and response_data.get('status') == 'success':
        text_result = response_data.get('text', '')
        if text_result:
            speak(f"The text says: {text_result}")
        else:
            speak("I could not find any text to read.")
    else:
        # The capture_and_send_image function already speaks on failure,
        # so we just print a log here.
        print("--- Task failed: read_text_with_ocr")


def information_retrieval(query):
    speak(f"Getting information about {query}.")
    try:
        response = requests.post(f"{INFERENCE_SERVER_URL}/predict/information", json={'text': query}, timeout=30)
        if response.status_code == 200:
            response_data = response.json()
            if response_data.get('status') == 'success':
                speak(response_data.get('answer', 'I could not find an answer.'))
            else:
                speak("I had trouble getting that information from the server.")
        else:
            speak("The AI server returned an error for the request.")
    except requests.exceptions.RequestException:
        speak("I could not connect to the AI server for that information.")

# ---------------- Voice Command ----------------
voice_cancel_event = threading.Event()

def get_intent_from_remote_ollama(text):
    try:
        response = requests.post(f"{INFERENCE_SERVER_URL}/predict/intent", json={'text': text}, timeout=10)
        if response.status_code == 200:
            response_data = response.json()
            if response_data.get('status') == 'success':
                return response_data.get('intent', 'unknown')
        return "unknown"
    except requests.exceptions.RequestException:
        return "unknown"

def listen_for_speech(phrase_time_limit=10):
    r = sr.Recognizer()
    try:
        print("Switching BT profile to HSP for microphone...")
        subprocess.run(["pactl", "set-card-profile", BT_CARD_NAME, "headset_head_unit"], check=True, capture_output=True)
        time.sleep(1) 

        with sr.Microphone() as source:
            print("Listening...")
            r.pause_threshold = 1.0
            r.adjust_for_ambient_noise(source)
            
            while not voice_cancel_event.is_set():
                try:
                    audio = r.listen(source, timeout=1.5, phrase_time_limit=phrase_time_limit)
                    text = r.recognize_google(audio)
                    print(f"Recognized: '{text}'")
                    return text
                except sr.WaitTimeoutError:
                    continue
                except sr.UnknownValueError:
                    print("--- Speech recognition could not understand audio ---")
                    return None
                except sr.RequestError as e:
                    print(f"--- Could not request results from Google Speech Recognition service; {e} ---")
                    speak("Sorry, my speech service is down.")
                    return None
    except Exception as e:
        print(f"An error occurred during speech recognition setup: {e}")
        speak("There was a problem with the microphone.")
        return None
    finally:
        print("Switching BT profile back to A2DP for high-quality audio...")
        subprocess.run(["pactl", "set-card-profile", BT_CARD_NAME, "a2dp_sink"], capture_output=True)

def process_voice_command():
    cancel_all_speech()
    voice_cancel_event.clear() 
    speak("Please state your command now.")
    text = listen_for_speech()

    if voice_cancel_event.is_set():
        print("--- Voice command processing cancelled by user ---")
        return 

    if not text:
        print("--- Voice command failed (no text recognized) ---")
        speak("Sorry, I could not understand what you said.")
        return

    intent = get_intent_from_remote_ollama(text)

    VISION_TASK_MAP = {
        'object_counting': ("General Object Counting", Normal_coco_inference),
        'angle_finding': ("Find Object Angles", Find_deg_of_all_objs),
        'currency_detection': ("Currency Detection", Currency_detection),
        'depth_prediction': ("Depth Prediction", depth_model_test),
        'normal_scene_description': ("Scene Description", get_normal_scene_description),
        'detailed_scene_description': ("Detailed Scene Description", get_detailed_scene_description)
    }

    if intent == 'information':
        threading.Thread(target=information_retrieval, args=(text,), daemon=True).start()
    elif intent == 'navigate':
        destination = text.lower().replace("navigate to", "").replace("navigation to", "").strip()
        if destination:
            speak(f"Okay, navigating to {destination}")
            navigation_manager.start_navigation(destination, (current_lat, current_lon))
        else:
            speak("Please specify a destination for navigation.")
    elif intent in VISION_TASK_MAP:
        task_name, function_to_run = VISION_TASK_MAP[intent]
        speak(f"Okay, starting {task_name}.")
        with task_lock:
            task_queue.clear(); task_queue.append((task_name, function_to_run))
        new_task_event.set()
    else:
        speak("Sorry, I didn't understand that command.")

def ask_and_start_navigation():
    cancel_all_speech()
    voice_cancel_event.clear()
    speak("Where would you like to go?")
    destination_text = listen_for_speech(phrase_time_limit=15)

    if voice_cancel_event.is_set():
        print("--- Navigation command cancelled by user ---")
        return

    if not destination_text:
        print("--- Navigation command failed (no destination recognized) ---")
        speak("Sorry, I didn't hear a destination.")
        return

    navigation_manager.start_navigation(destination_text, (current_lat, current_lon))

def cancel_voice_command():
    """Cancels an active listening session and clears any stale messages."""
    print("--- Voice cancellation requested ---")
    with speech_queue.mutex:
        speech_queue.queue.clear()
    speak("Cancelled.")
    voice_cancel_event.set()

# ---------------- Task Management ----------------
task_queue = []; task_lock = threading.Lock(); new_task_event = threading.Event()

def inference_worker():
    while True:
        new_task_event.wait(); new_task_event.clear()
        with task_lock:
            if not task_queue: continue
            task_name, function_to_run = task_queue.pop(0)
        try:
            function_to_run()
        except Exception as e:
            print(f"Error in task '{task_name}': {e}")
            speak(f"An error occurred in the {task_name} task.")

# ---------------- Navigation Update Thread ----------------
def navigation_updater_thread():
    while True:
        if navigation_manager.is_on_route:
            lat, lon = current_lat, current_lon
            navigation_manager.update(lat, lon)
        time.sleep(3) 

# ---------------- Flask API ----------------
app = Flask(__name__)
# <-- MODIFIED: KEY_TASK_MAP updated with key '8' -->
KEY_TASK_MAP = {
    '1': ("General Object Counting", Normal_coco_inference),
    '2': ("Find Object Angles", Find_deg_of_all_objs),
    '3': ("Currency Detection", Currency_detection),
    '4': ("Activate Voice Command", process_voice_command),
    '5': ("Start Navigation", ask_and_start_navigation),
    '6': ("Cancel Navigation", navigation_manager.cancel_navigation),
    '7': ("Detailed Scene Description", get_detailed_scene_description),
    '8': ("Read Text", read_text_with_ocr), # <-- ADDED: Key 8 for OCR
    'A': ("Depth Prediction", depth_model_test),
    'B': ("Normal Scene Description", get_normal_scene_description),
    'C': ("CANCEL SPEECH", cancel_all_speech),
    'D': ("Cancel Voice Command", cancel_voice_command) 
}

@app.route('/run_task/<key>', methods=['GET'])
def run_task(key):
    if key in ['6', 'C', 'D']:
        task_name, function_to_run = KEY_TASK_MAP[key]
        function_to_run()
        return jsonify({"status": "success", "message": f"Action '{task_name}' executed."}), 200

    if key in KEY_TASK_MAP:
        task_name, function_to_run = KEY_TASK_MAP[key]
        
        if key in ['4', '5']:
            threading.Thread(target=function_to_run, daemon=True).start()
        else:
            cancel_all_speech()
            speak(f"Activating {task_name}.")
            with task_lock:
                task_queue.clear(); task_queue.append((task_name, function_to_run))
            new_task_event.set()
        return jsonify({"status": "success", "message": f"Task '{task_name}' initiated."}), 200
    else:
        speak("Invalid key received.")
        return jsonify({"status": "error", "message": "Invalid key."}), 404

@app.route('/gps', methods=['GET'])
def gps_update():
    global current_lat, current_lon
    try:
        current_lat = float(request.args.get('lat'))
        current_lon = float(request.args.get('lon'))
    except (ValueError, TypeError) as e:
        print(f"Invalid GPS data received: {e}")
    return "OK"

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
    threading.Thread(target=navigation_updater_thread, daemon=True).start()

    local_ip = get_local_ip()
    print(f"MAIN APP SERVER IS RUNNING ON IP: {local_ip}:5001")
    speak("System initialized and server is running.")

    app.run(host='0.0.0.0', port=5001)
