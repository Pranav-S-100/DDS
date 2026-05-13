import time


class FPSManager:

    def __init__(self):

        self.prev_time = 0
        self.fps = 0

    def update(self):

        current_time = time.time()

        self.fps = 1 / (current_time - self.prev_time + 0.0001)

        self.prev_time = current_time

        return int(self.fps)