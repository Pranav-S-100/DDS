import cv2
import numpy as np


class HeadPoseDetector:

    def __init__(self):

        # 3D model points (generic face model)
        self.model_points = np.array([
            (0.0, 0.0, 0.0),          # Nose tip
            (0.0, -330.0, -65.0),     # Chin
            (-225.0, 170.0, -135.0),  # Left eye corner
            (225.0, 170.0, -135.0),   # Right eye corner
            (-150.0, -150.0, -125.0), # Left mouth
            (150.0, -150.0, -125.0)   # Right mouth
        ])

    def get_head_pose(self, frame, landmarks):

        h, w = frame.shape[:2]

        # Camera matrix
        focal_length = w
        center = (w / 2, h / 2)

        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype="double")

        dist_coeffs = np.zeros((4, 1))

        # 2D image points from MediaPipe landmarks
        image_points = np.array([
            landmarks[1],    # Nose tip
            landmarks[152],  # Chin
            landmarks[33],   # Left eye corner
            landmarks[263],  # Right eye corner
            landmarks[61],   # Left mouth
            landmarks[291]   # Right mouth
        ], dtype="double")

        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.model_points,
            image_points,
            camera_matrix,
            dist_coeffs
        )

        if not success:
            return None

        # Convert to rotation matrix
        rmat, _ = cv2.Rodrigues(rotation_vector)

        # Get angles
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

        x, y, z = angles  # pitch, yaw, roll

        return x, y, z

    def get_head_status(self, angles):

        if angles is None:
            return "NO FACE", (255, 255, 255)

        pitch, yaw, roll = angles

        # Threshold tuning
        if pitch > 15:
            return "LOOKING DOWN", (0, 0, 255)
        elif yaw > 15:
            return "LOOKING RIGHT", (0, 255, 255)
        elif yaw < -15:
            return "LOOKING LEFT", (0, 255, 255)
        else:
            return "FORWARD", (0, 255, 0)