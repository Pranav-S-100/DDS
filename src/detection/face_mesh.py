import cv2
import mediapipe as mp


class FaceMeshDetector:

    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh

        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.mp_drawing = mp.solutions.drawing_utils

        self.drawing_spec = self.mp_drawing.DrawingSpec(
            color=(0, 255, 255),
            thickness=1,
            circle_radius=1
        )

    def process_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.face_mesh.process(rgb)
        rgb.flags.writeable = True
        return results

    def draw_face_mesh(self, frame, results):

        if not results or not results.multi_face_landmarks:
            return frame

        for face_landmarks in results.multi_face_landmarks:
            try:
                self.mp_drawing.draw_landmarks(
                    frame,
                    face_landmarks,
                    self.mp_face_mesh.FACEMESH_CONTOURS,
                    self.drawing_spec,
                    self.drawing_spec
                )
            except:
                pass

        return frame

    def get_landmark_points(self, frame, results):

        if not results or not results.multi_face_landmarks:
            return []

        h, w = frame.shape[:2]
        all_faces = []

        for face_landmarks in results.multi_face_landmarks:

            points = []

            for lm in face_landmarks.landmark:

                x = int(lm.x * w)
                y = int(lm.y * h)

                # 🔥 SAFETY CLAMP
                x = max(0, min(w - 1, x))
                y = max(0, min(h - 1, y))

                points.append((x, y))

            all_faces.append(points)

        return all_faces