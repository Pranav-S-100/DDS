import cv2
import mediapipe as mp


class FaceDetector:

    def __init__(self, min_detection_confidence=0.5):

        self.mp_face_detection = mp.solutions.face_detection

        self.detector = self.mp_face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=min_detection_confidence
        )

    def detect_faces(self, frame):

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = self.detector.process(rgb_frame)

        detections = []

        if results.detections:

            image_height, image_width, _ = frame.shape

            for detection in results.detections:

                bbox = detection.location_data.relative_bounding_box

                x = int(bbox.xmin * image_width)
                y = int(bbox.ymin * image_height)
                w = int(bbox.width * image_width)
                h = int(bbox.height * image_height)

                confidence = int(
                    detection.score[0] * 100
                )

                detections.append({
                    "bbox": (x, y, w, h),
                    "confidence": confidence
                })

        return detections