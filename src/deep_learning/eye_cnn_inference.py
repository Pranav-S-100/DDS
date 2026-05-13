import torch
import cv2
import numpy as np

from src.deep_learning.cnn_model import EyeCNN


class EyeCNNInference:

    def __init__(self, model_path):

        self.device = torch.device("cpu")

        self.model = EyeCNN().to(self.device)

        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device)
        )

        self.model.eval()

    def preprocess(self, eye_img):

        eye_img = cv2.resize(eye_img, (64, 64))

        eye_img = eye_img / 255.0

        eye_img = (eye_img - 0.5) / 0.5

        eye_img = np.transpose(eye_img, (2, 0, 1))

        eye_img = np.expand_dims(eye_img, axis=0)

        return torch.tensor(eye_img, dtype=torch.float32)

    def predict(self, eye_img):

        input_tensor = self.preprocess(eye_img).to(self.device)

        with torch.no_grad():

            output = self.model(input_tensor)

            _, predicted = torch.max(output, 1)

        return predicted.item()  # 0 = closed, 1 = open