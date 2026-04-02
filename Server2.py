from dronekit import connect, VehicleMode
from pymavlink import mavutil
from flask import Flask, Response, jsonify
from picamera2 import Picamera2
import time
import argparse
import threading
import math
import cv2
import numpy as np

# ---------- Flask App ----------
app = Flask(__name__)

# ---------- Global vehicle reference ----------
vehicle = None

# ---------- Camera ----------
picam2 = None
def init_camera():
    global picam2
    try:
        picam2 = Picamera2()
        config = picam2.create_video_configuration(main={"size": (640, 480)})
        picam2.configure(config)
        picam2.start()
        print("✅ Pi Camera (CSI) started")
        return True
    except Exception as e:
        print(f"⚠️ Camera failed: {e}")
        return False

# ---------- Video Feed ----------
def generate_frames():
    while picam2:
        try:
            frame = picam2.capture_array()
            ret, jpeg = cv2.imencode('.jpg', frame)
            if ret:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
        except Exception as e:
            print(f"Camera error: {e}")
            break
        time.sleep(0.03)  # ~30 fps

@app.route('/video_feed')
def video_feed():
    if not picam2:
        return "Camera not available", 503
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# ---------- Telemetry Endpoint ----------
@app.route('/api/telemetry')
def telemetry():
    if not vehicle:
        return jsonify({"error": "Vehicle not connected"})
    data = {
        "timestamp": time.time(),
        "battery": {
            "voltage": vehicle.battery.voltage if vehicle.battery else None,
            "current": vehicle.battery.current if vehicle.battery else None,
            "level": vehicle.battery.level if vehicle.battery else None,
        },
        "mode": vehicle.mode.name if vehicle.mode else None,
        "armed": vehicle.armed,
        "altitude": vehicle.rangefinder.distance if vehicle.rangefinder else None,
        "attitude": {
            "roll": vehicle.attitude.roll if vehicle.attitude else None,
            "pitch": vehicle.attitude.pitch if vehicle.attitude else None,
            "yaw": vehicle.attitude.yaw if vehicle.attitude else None,
        },
        "ekf_ok": vehicle.ekf_ok,
        "heading": vehicle.heading,
    }
    return jsonify(data)

# ---------- Simple Web Page ----------
@app.route('/')
def index():
    return """
    <html>
        <head><title>Drone Control + Telemetry</title></head>
        <body>
            <h1>Drone Telemetry & Video</h1>
            <img src="/video_feed" width="640" height="480">
            <h2>Live Telemetry</h2>
            <pre id="data">Loading...</pre>
            <script>
                async function fetchData() {
                    const response = await fetch('/api/telemetry');
                    const data = await response.json();
                    document.getElementById('data').innerText = JSON.stringify(data, null, 2);
                }
                setInterval(fetchData, 500);
                fetchData();
            </script>
        </body>
    </html>
    """

def start_web_server():
    app.run(host='0.0.0.0', port=5000, threaded=True, use_reloader=False)

# ---------- Flight Control Functions (from your demo8.py) ----------
def to_quaternion(roll=0.0, pitch=0.0, yaw=0.0):
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy
    ]

def get_filtered_altitude(vehicle, prev_alt):
    raw = vehicle.rangefinder.distance
    if raw is None:
        return prev_alt
    if raw < 0 or raw > 3:
        return prev_alt
    if prev_alt is not None and abs(raw - prev_alt) > 0.5:
        return prev_alt
    if prev_alt is None:
        return raw
    return 0.7 * prev_alt + 0.3 * raw

def check_mode_exit(vehicle):
    if vehicle.mode.name != "GUIDED_NOGPS":
        print(f"⚠️ Pilot switched to {vehicle.mode.name}")
        return True
    return False

def attitude_loop(vehicle, thrust_state, fixed_yaw):
    while True:
        q = to_quaternion(0, 0, fixed_yaw)
        msg = vehicle.message_factory.set_attitude_target_encode(
            0, 0, 0,
            0b00000000,
            q,
            0, 0, 0,
            thrust_state["value"]
        )
        vehicle.send_mavlink(msg)
        vehicle.flush()
        time.sleep(0.1)

def arm_and_takeoff(vehicle, target_alt=1.0):
    print("🚀 Starting takeoff...")
    vehicle.parameters['ARMING_CHECK'] = 0
    vehicle.mode = VehicleMode("GUIDED_NOGPS")
    time.sleep(2)
    print("🔓 Arming motors...")
    vehicle.armed = True
    while not vehicle.armed:
        print("Waiting for arming...")
        time.sleep(1)
    time.sleep(1)
    takeoff_yaw = vehicle.attitude.yaw
    print(f"🔒 Locked Yaw: {takeoff_yaw}")
    print("🛫 Takeoff started")
    thrust_state = {"value": 0.6}
    thread = threading.Thread(
        target=attitude_loop,
        args=(vehicle, thrust_state, takeoff_yaw),
        daemon=True
    )
    thread.start()
    prev_alt = None
    Kp = 0.4
    start_time = time.time()
    TIMEOUT = 8
    while True:
        if check_mode_exit(vehicle):
            return False
        elapsed = time.time() - start_time
        alt = get_filtered_altitude(vehicle, prev_alt)
        prev_alt = alt
        print(f"Altitude: {alt} | Time: {elapsed:.1f}s")
        if alt is None:
            thrust = 0.6
        else:
            error = target_alt - alt
            thrust = 0.5 + (Kp * error)
            thrust = max(0.45, min(0.7, thrust))
        thrust_state["value"] = thrust
        if alt is not None and abs(target_alt - alt) < 0.1:
            print("✅ Stable hover reached")
            break
        if elapsed > TIMEOUT:
            print("⚠️ Timeout reached! Switching to hover...")
            break
        time.sleep(0.2)
    return True

def hover(vehicle, duration, target_alt):
    print(f"🛑 Hovering for {duration}s")
    prev_alt = None
    Kp = 0.4
    start = time.time()
    while time.time() - start < duration:
        if check_mode_exit(vehicle):
            return False
        alt = get_filtered_altitude(vehicle, prev_alt)
        prev_alt = alt
        print(f"Hover Altitude: {alt}")
        if alt is not None:
            error = target_alt - alt
            thrust = 0.5 + (Kp * error)
            thrust = max(0.45, min(0.7, thrust))
        time.sleep(0.2)
    return True

def land(vehicle):
    print("🛬 Landing...")
    vehicle.mode = VehicleMode("LAND")
    while vehicle.armed:
        print("Descending...")
        time.sleep(1)
    print("✅ Landed successfully")

def mission(vehicle):
    target_alt = 1.0
    if not arm_and_takeoff(vehicle, target_alt):
        return
    if not hover(vehicle, 10, target_alt):
        return
    land(vehicle)

# ---------- Main ----------
def connectMyCopter():
    parser = argparse.ArgumentParser()
    parser.add_argument('--connect')
    args = parser.parse_args()
    connection_string = args.connect or '/dev/serial0'
    print(f"Connecting to {connection_string}...")
    vehicle = connect(connection_string, baud=57600, wait_ready=True)
    print("✅ Connected!")
    return vehicle

if __name__ == "__main__":
    # Start web server in a background thread
    web_thread = threading.Thread(target=start_web_server, daemon=True)
    web_thread.start()
    time.sleep(1)  # give Flask a moment to start

    # Initialize camera
    init_camera()

    # Connect to Pixhawk
    vehicle = connectMyCopter()

    try:
        mission(vehicle)
    except KeyboardInterrupt:
        print("⚠️ Emergency stop — landing")
        vehicle.mode = VehicleMode("LAND")
    finally:
        vehicle.close()