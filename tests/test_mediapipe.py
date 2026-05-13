import mediapipe as mp

print("MediaPipe imported successfully")

mp_face_detection = mp.solutions.face_detection

face_detection = mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.5
)

print("Face Detection initialized successfully")