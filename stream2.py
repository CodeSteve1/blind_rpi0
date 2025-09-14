from picamera2 import Picamera2
import time

cam = Picamera2()
cam.configure(cam.create_preview_configuration())
cam.start()
time.sleep(5)
cam.capture_file("image.jpg")
cam.stop()
