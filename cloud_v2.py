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
from flask import Flask, jsonify, request
import subprocess
from shapely.geometry import Point, LineString
from datetime import datetime, timedelta
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderUnavailable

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

# Uncomment the line below to run Bluetooth connection logic on startup
# connect_bt_headphones()

# ---------------- Text-to-Speech Setup ----------------
speech_queue = queue.Queue()

def _speak_worker():
    while True:
        try:
            text = speech_queue.get(block=True)
            if text is None: break

            subprocess.run(
                ["pactl", "suspend-sink", BT_SINK_NAME, "0"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )

            print(f"Speaking via espeak on {BT_SINK_NAME}: '{text}'")
            subprocess.run(
                ['espeak', '-a', '200', '-s', '170', text],
                env={**os.environ, "PULSE_SINK": BT_SINK_NAME},
                check=True,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE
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
# --- AI Server Config ---
INFERENCE_SERVER_IP = "10.228.148.5"
INFERENCE_SERVER_URL = f"http://app.stevesam.net"
VIDEO_SOURCE = 0 #'http://10.57.80.251:5000/video_feed'

# --- Navigation Config ---
ORS_API_KEY = "5b3ce3597851110001cf6248e089820ca212400bae8771bd61b22445" # Use your key
ROUTING_PROFILE = "foot-walking"
OFF_ROUTE_THRESHOLD_METERS = 30
SPEAK_INSTRUCTION_THRESHOLD_METERS = 15
GEO_USER_AGENT = "PythonConsoleNavigator/1.0"

# --- GLOBAL GPS STATE ---
current_lat = 13.0827  # Default: Chennai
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
        if self.is_on_route:
            self.speak("Navigation cancelled.")
            self.reset_state()
        else:
            self.speak("No active route to cancel.")

    def start_navigation(self, destination_address, start_coords):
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
                print(f"Could not find coordinates for: {address}")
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
        print("\nCalculating walking route...")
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
                print("Route calculated successfully. Let's go!")
                self.speak("Route found. Starting navigation.")
            else:
                print(f"Error: Received status {response.status_code} from routing API.")
                self.speak("The routing service returned an error.")
                self.is_on_route = False
        except requests.RequestException as e:
            print(f"Network Error: {e}")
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
                print("Off route. Recalculating.")
                self.speak("Off route. Recalculating.")
                self._get_route((lat, lon), self.destination_coords)
                self.last_recalculation_time = time.time()
            return

        step = self.current_route["steps"][self.current_step_index]
        next_turn_waypoint_index = step["way_points"][1]
        next_turn_coords = self.current_route["path_coords"][next_turn_waypoint_index]
        distance_to_turn_m = current_point.distance(Point(next_turn_coords)) * 111000
        turn_description = self._get_turn_description(step["turn_angle"])

        # --- CONSOLE DISPLAY ---
        print("\n--- WALKING NAVIGATION UPDATE ---")
        print(f"Location: {lat:.4f}, {lon:.4f} | {self.eta_display_str}")
        if "Continue" in turn_description:
            full_instruction = f"-> {step['instruction']}"
        else:
            full_instruction = f"-> {turn_description}, then {step['instruction'].lower()}"
        print(full_instruction)
        print(f"   (in {distance_to_turn_m:.0f} meters)")
        print("---------------------------------")

        # --- VOICE GUIDANCE LOGIC ---
        if self.last_spoken_step_index != self.current_step_index:
            instruction_to_speak = f"{full_instruction.replace('-> ', '')}, in {distance_to_turn_m:.0f} meters"
            self.speak(instruction_to_speak)
            self.last_spoken_step_index = self.current_step_index

        if distance_to_turn_m < SPEAK_INSTRUCTION_THRESHOLD_METERS:
            if self.current_step_index >= len(self.current_route["steps"]) - 1:
                if distance_to_turn_m < 10 and self.last_spoken_step_index != "arrived":
                    arrival_message = "You have arrived at your destination."
                    print(arrival_message)
                    self.speak(arrival_message)
                    self.last_spoken_step_index = "arrived"
                    self.reset_state()
            else:
                self.current_step_index += 1

# Instantiate the Navigation Manager
navigation_manager = NavigationManager(speak_function=speak)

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
        
def listen_for_speech(timeout=7, phrase_time_limit=10):
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening...")
        r.pause_threshold = 1.0
        r.adjust_for_ambient_noise(source)
        try:
            audio = r.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
            text = r.recognize_google(audio)
            print(f"Recognized: {text}")
            return text
        except sr.WaitTimeoutError:
            print("Listening timed out.")
            speak("I didn't hear anything.")
            return None
        except sr.UnknownValueError:
            speak("Sorry, I could not understand what you said.")
            return None
        except sr.RequestError:
            speak("Sorry, my speech service is down.")
            return None
        except Exception as e:
            print(f"Error in listening: {e}")
            speak("An unexpected error occurred while listening.")
            return None

def process_voice_command():
    speak("Please state your command now.")
    text = listen_for_speech()
    if not text:
        return

    intent = get_intent_from_remote_ollama(text)

    VISION_TASK_MAP = {
        'object_counting': ("General Object Counting", Normal_coco_inference),
        'angle_finding': ("Find Object Angles", Find_deg_of_all_objs),
        'currency_detection': ("Currency Detection", Currency_detection),
        'depth_prediction': ("Depth Prediction", depth_model_test)
    }

    if intent == 'information':
        threading.Thread(target=information_retrieval, args=(text,), daemon=True).start()
    elif intent == 'navigate':
        destination = text.lower().replace("navigate to", "").replace("navigation to", "").strip()
        if destination:
            speak(f"Okay, navigating to {destination}")
            # Use global lat/lon as the starting point
            navigation_manager.start_navigation(destination, (current_lat, current_lon))
        else:
            speak("Please specify a destination for navigation.")
    elif intent in VISION_TASK_MAP:
        task_name, function_to_run = VISION_TASK_MAP[intent]
        print(f"Intent detected: '{intent}'. Queuing task.")
        speak(f"Okay, starting {task_name}.")
        with task_lock:
            task_queue.clear(); task_queue.append((task_name, function_to_run))
        new_task_event.set()
    else:
        speak("Sorry, I didn't understand that command.")

# --- Special Task for Key '5' ---
def ask_and_start_navigation():
    speak("Where would you like to go?")
    destination_text = listen_for_speech(timeout=10, phrase_time_limit=15)
    if destination_text:
        navigation_manager.start_navigation(destination_text, (current_lat, current_lon))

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

# ---------------- Navigation Update Thread ----------------
def navigation_updater_thread():
    while True:
        if navigation_manager.is_on_route:
            # Use a copy of the global variables to be thread-safe
            lat, lon = current_lat, current_lon
            navigation_manager.update(lat, lon)
        time.sleep(3) # Update navigation every 3 seconds

# ---------------- Flask API ----------------
app = Flask(__name__)
KEY_TASK_MAP = {
    '1': ("General Object Counting", Normal_coco_inference),
    '2': ("Find Object Angles", Find_deg_of_all_objs),
    '3': ("Currency Detection", Currency_detection),
    '4': ("Activate Voice Command", process_voice_command),
    '5': ("Start Navigation", ask_and_start_navigation), # New Navigation Task
    'A': ("Depth Prediction", depth_model_test)
}

@app.route('/run_task/<key>', methods=['GET'])
def run_task(key):
    # Handle navigation cancellation directly for immediate response
    if key == '6':
        print("\nReceived request for key '6'. Task: 'Cancel Navigation'")
        navigation_manager.cancel_navigation()
        return jsonify({"status": "success", "message": "Navigation cancelled."}), 200

    if key in KEY_TASK_MAP:
        task_name, function_to_run = KEY_TASK_MAP[key]
        print(f"\nReceived request for key '{key}'. Task: '{task_name}'")
        
        # Voice command is handled in its own thread to not block the server
        if key == '4':
            threading.Thread(target=process_voice_command, daemon=True).start()
        else: # Queue other tasks
            speak(f"Activating {task_name}.")
            with task_lock:
                task_queue.clear(); task_queue.append((task_name, function_to_run))
            new_task_event.set()
        return jsonify({"status": "success", "message": f"Task '{task_name}' initiated."}), 200
    else:
        speak("Invalid key received.")
        return jsonify({"status": "error", "message": "Invalid key."}), 404

@app.route('/gps', methods=['POST'])
def gps_update():
    global current_lat, current_lon
    lat = request.form.get('lat')
    lon = request.form.get('lon')
    try:
        current_lat = float(lat)
        current_lon = float(lon)
        # print(f"GPS updated: {current_lat}, {current_lon}") # Optional: for debugging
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
    print("---------------------------------------------------------")
    print(f"MAIN APP SERVER IS RUNNING ON IP: {local_ip}")
    print("This is the IP your ESP32 should connect to.")
    print("---")
    print(f"This app is configured to connect to the AI Inference Server at: {INFERENCE_SERVER_IP}")
    print("---")
    print("GPS updates should be POSTed to: http://<your_ip>:5001/gps")
    print("---------------------------------------------------------")
    speak("System initialized and server is running.")

    app.run(host='0.0.0.0', port=5001)
