import cv2
from datetime import datetime

from src.core.camera_manager import CameraManager
from src.core.fps_manager import FPSManager
from src.core.logger import Logger

from src.ui.ui_manager import UIManager

from src.detection.face_detector import FaceDetector
from src.detection.face_mesh import FaceMeshDetector
from src.detection.eye_detector import EyeDetector
from src.detection.blink_detector import BlinkDetector
from src.detection.mouth_detector import MouthDetector
from src.detection.fatigue_analyzer import FatigueAnalyzer
from src.detection.temporal_fatigue import TemporalFatigue
from src.detection.head_pose_detector import HeadPoseDetector

from src.utils.alert_manager import AlertManager

from src.deep_learning.eye_cnn_inference import EyeCNNInference
from src.utils.eye_cropper import EyeCropper


WINDOW_NAME = "Drowsiness Detection System"


class DrowsinessApp:

    def __init__(self):

        # ===== CAMERA =====
        self.camera = CameraManager(camera_index=0)

        if not self.camera.is_opened():
            Logger.log("ERROR: Camera index 0 failed, trying 1...")
            self.camera = CameraManager(camera_index=1)

            if not self.camera.is_opened():
                raise RuntimeError("Camera not accessible")

        Logger.log("CAMERA CONNECTED")

        self.fps_manager = FPSManager()

        self.face_detector = FaceDetector()
        self.face_mesh = FaceMeshDetector()
        self.eye_detector = EyeDetector()
        self.blink_detector = BlinkDetector()
        self.mouth_detector = MouthDetector()
        self.fatigue_analyzer = FatigueAnalyzer()

        self.temporal_fatigue = TemporalFatigue(window_size=60)
        self.head_pose_detector = HeadPoseDetector()

        self.eye_cnn = EyeCNNInference(
            model_path="src/deep_learning/best_eye_cnn_model.pth"
        )

        self.alert_manager = AlertManager()

        self.recording = False
        self.video_writer = None

        self.alert_state = False
        self.true_count = 0
        self.false_count = 0

        self.TRIGGER_THRESHOLD = 12
        self.RESET_THRESHOLD = 18

        Logger.log("SYSTEM INITIALIZED")

    def run(self):

        Logger.log("SYSTEM RUNNING")

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        while True:

            frame = self.camera.read_frame()

            if frame is None:
                continue

            frame = cv2.resize(frame, (960, 540))

            # 🔥 ALWAYS SHOW CAMERA FIRST (CRITICAL FIX)
            cv2.imshow(WINDOW_NAME, frame)

            # ===== PROCESS ON COPY =====
            process_frame = frame.copy()

            fps = self.fps_manager.update()

            try:
                # ===== FACE DETECTION =====
                detections = self.face_detector.detect_faces(process_frame)
                process_frame = UIManager.draw_face_detection(process_frame, detections)

                # ===== FACE MESH =====
                mesh_results = self.face_mesh.process_frame(process_frame)
                landmark_points = self.face_mesh.get_landmark_points(process_frame, mesh_results)
                process_frame = self.face_mesh.draw_face_mesh(process_frame, mesh_results)

                process_frame = UIManager.draw_ui(process_frame, fps)

                if landmark_points:

                    face_landmarks = landmark_points[0]

                    # ===== HEAD POSE =====
                    head_status = ("CENTER", (0, 255, 0))
                    try:
                        angles = self.head_pose_detector.get_head_pose(process_frame, face_landmarks)
                        head_status = self.head_pose_detector.get_head_status(angles)
                    except:
                        pass

                    process_frame = UIManager.draw_head_pose(process_frame, head_status)

                    # ===== EYE =====
                    eye_data = self.eye_detector.analyze_eyes(process_frame, face_landmarks)
                    process_frame = UIManager.draw_eye_status(process_frame, eye_data)

                    # ===== CNN =====
                    cnn_eye_closed = False
                    try:
                        left_eye = EyeCropper.crop_eye(process_frame, face_landmarks, EyeCropper.LEFT_EYE)
                        right_eye = EyeCropper.crop_eye(process_frame, face_landmarks, EyeCropper.RIGHT_EYE)

                        preds = []

                        if left_eye is not None:
                            preds.append(self.eye_cnn.predict(left_eye))
                        if right_eye is not None:
                            preds.append(self.eye_cnn.predict(right_eye))

                        if preds:
                            cnn_eye_closed = (len(preds) - sum(preds)) > sum(preds)

                    except:
                        pass

                    final_eye_closed = eye_data["eye_closed"] or cnn_eye_closed

                    # ===== BLINK =====
                    blink_data = self.blink_detector.update(final_eye_closed)
                    process_frame = UIManager.draw_blink_status(process_frame, blink_data)

                    # ===== MOUTH =====
                    mouth_data = self.mouth_detector.analyze_mouth(process_frame, face_landmarks)
                    process_frame = UIManager.draw_yawn_status(process_frame, mouth_data)

                    # ===== FATIGUE =====
                    fatigue_data = self.fatigue_analyzer.analyze(
                        eye_data, blink_data, mouth_data
                    )
                    process_frame = UIManager.draw_fatigue_status(process_frame, fatigue_data)

                    # ===== TEMPORAL =====
                    temporal_data = self.temporal_fatigue.update(
                        fatigue_data["fatigue_score"]
                    )
                    process_frame = UIManager.draw_temporal_status(process_frame, temporal_data)

                    # ===== ALERT =====
                    alert_condition = (
                        temporal_data["status"] == "CRITICAL"
                        or (blink_data["drowsy"] and mouth_data["yawn_count"] >= 2)
                        or (mouth_data["yawn_count"] >= 4)
                    )

                    if alert_condition:
                        self.true_count += 1
                        self.false_count = 0
                    else:
                        self.false_count += 1
                        self.true_count = 0

                    if not self.alert_state and self.true_count >= self.TRIGGER_THRESHOLD:
                        self.alert_state = True
                        self.alert_manager.trigger_alert()

                    if self.alert_state and self.false_count >= self.RESET_THRESHOLD:
                        self.alert_state = False
                        self.alert_manager.reset_alert()
                        self.true_count = 0
                        self.false_count = 0
                        self.temporal_fatigue.history.clear()

                    self.alert_manager.update()

                    if self.alert_state:
                        process_frame = UIManager.draw_alert(process_frame)

                # 🔥 FINAL DISPLAY (PROCESSED FRAME)
                cv2.imshow(WINDOW_NAME, process_frame)

            except Exception as e:
                print("PIPELINE ERROR:", e)

            key = cv2.waitKey(1) & 0xFF

            if key == 27:
                break

        self.cleanup()

    def cleanup(self):

        self.camera.release()

        if self.video_writer:
            self.video_writer.release()

        cv2.destroyAllWindows()

        Logger.log("SYSTEM CLOSED")


if __name__ == "__main__":
    app = DrowsinessApp()
    app.run()