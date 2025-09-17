import subprocess
import time
import queue
import threading

speech_queue = queue.Queue()

BT_SINK_NAME = "bluez_sink.AC_80_0A_4C_1F_9F.headset_head_unit"

def list_pulse_sinks():
    result = subprocess.run(
        ["pactl", "list", "short", "sinks"],
        capture_output=True, text=True
    )
    sinks = []
    for line in result.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            sinks.append(parts[1])
    return sinks

def is_bt_sink_available():
    sinks = list_pulse_sinks()
    return BT_SINK_NAME in sinks

def _speak_worker():
    while True:
        try:
            text = speech_queue.get(block=True)

            # Wait until Bluetooth sink appears
            while not is_bt_sink_available():
                print("Bluetooth sink not available. Waiting before TTS...")
                time.sleep(2)

            print(f"Speaking via espeak: '{text}'")
            subprocess.run(
                ['espeak', '-a', '200', '-s', '170', text],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            speech_queue.task_done()
        except Exception as e:
            print(f"Error in TTS worker: {e}")
            time.sleep(2)

def speak(text):
    """Queue text to be spoken by the TTS worker, only if BT sink is available."""
    speech_queue.put(text)
    print(f"Queued for speech: '{text}'")

# Start worker thread at program init
threading.Thread(target=_speak_worker, daemon=True).start()
