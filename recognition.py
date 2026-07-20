import cv2
import face_recognition


def connect_to_camera(url):
    """Connect to a camera by URL or index. Supports IP cameras and USB webcams."""
    url = url.strip()

    # Local webcam (index 0, 1, etc.)
    if url.isdigit():
        idx = int(url)
        # Try CAP_ANY first (fails fast if no camera), then DSHOW for Windows
        camera = cv2.VideoCapture(idx)
        if not camera.isOpened():
            camera = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if camera.isOpened():
            _reduce_buffer(camera)
        return camera if camera.isOpened() else None

    # IP camera URL (http://, rtsp://, etc.)
    # Try multiple backends for best compatibility
    for api in [cv2.CAP_FFMPEG, cv2.CAP_ANY, None]:
        try:
            if api is not None:
                camera = cv2.VideoCapture(url, api)
            else:
                camera = cv2.VideoCapture(url)
            if camera.isOpened():
                _reduce_buffer(camera)
                return camera
        except Exception:
            continue

    return None


def _reduce_buffer(camera):
    """Reduce camera buffer size for lower latency."""
    try:
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    try:
        camera.set(cv2.CAP_PROP_FPS, 30)
    except Exception:
        pass


def get_frame_from_camera(camera):
    """Read a frame and return both the scaled-down version and original."""
    success, frame = camera.read()
    if not success:
        return None
    h, w = frame.shape[:2]
    scale = min(640 / w, 480 / h, 1.0)  # cap at 640x480, don't upscale
    small = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
    return small


def find_faces_in_frame(frame):
    """Detect face locations in frame. Tries HOG then CNN, then rotations."""
    import numpy as np
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Brightness correction for dark frames
    if rgb_frame.mean() < 80:
        gamma = 1.6
        inv_gamma = 1.0 / gamma
        table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)]).astype('uint8')
        rgb_frame = cv2.LUT(rgb_frame, table)

    used_frame = rgb_frame
    face_locations = face_recognition.face_locations(rgb_frame, model='hog')

    # Fallback to CNN if HOG finds nothing
    if len(face_locations) == 0:
        face_locations = face_recognition.face_locations(rgb_frame, model='cnn', number_of_times_to_upsample=0)

    # Try rotated frames as last resort
    if len(face_locations) == 0:
        for rotation in range(1, 4):
            rotated = np.ascontiguousarray(np.rot90(rgb_frame, k=rotation))
            fl = face_recognition.face_locations(rotated, model='hog')
            if len(fl) == 0:
                fl = face_recognition.face_locations(rotated, model='cnn', number_of_times_to_upsample=0)
            if len(fl) > 0:
                face_locations = fl
                used_frame = rotated
                break

    return face_locations, used_frame


def get_face_encodings(rgb_frame, face_locations):
    """Compute face encodings for detected face locations."""
    return face_recognition.face_encodings(rgb_frame, face_locations)


def recognize_faces(known_encodings, known_names, face_encodings):
    """Match face encodings against known database."""
    recognized_names = []
    for face_encoding in face_encodings:
        distances = face_recognition.face_distance(known_encodings, face_encoding)
        best_index = int(distances.argmin())
        best_distance = distances[best_index]
        name = known_names[best_index] if best_distance < 0.6 else 'Unknown'
        recognized_names.append(name)
    return recognized_names


def draw_results_on_frame(frame, face_locations, names):
    """Draw bounding boxes and labels on the original-sized frame."""
    for (top, right, bottom, left), name in zip(face_locations, names):
        color = (0, 0, 255) if name == 'Unknown' else (0, 255, 0)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return frame


def release_camera(camera):
    """Release the camera resource."""
    if camera is not None:
        camera.release()
