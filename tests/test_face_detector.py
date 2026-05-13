import sys
import os

sys.path.append(os.path.abspath("."))

from src.detection.face_detector import FaceDetector

detector = FaceDetector()

print("FACE DETECTOR INITIALIZED SUCCESSFULLY")