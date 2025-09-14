# camera_stream.py
from flask import Flask, render_template_string, Response
from picamera import PiCamera
from time import sleep
import io

app = Flask(__name__)
camera = PiCamera()
camera.resolution = (480,320)
camera.framerate = 15
sleep(2)  # let camera warm up

HTML_PAGE = """
<!doctype html>
<html>
<head>
    <title>Pi Camera Stream</title>
</head>
<body>
    <h1>Live Camera Stream</h1>
    <img src="{{ url_for('video_feed') }}">
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_PAGE)

def gen():
    stream = io.BytesIO()
    for _ in camera.capture_continuous(stream, format='jpeg', use_video_port=True):
        stream.seek(0)
        frame = stream.read()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        stream.seek(0)
        stream.truncate()

@app.route('/video_feed')
def video_feed():
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, threaded=True)
