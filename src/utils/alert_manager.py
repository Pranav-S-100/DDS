import time
import threading
import winsound


class AlertManager:

    def __init__(self):

        self.active = False
        self.last_trigger_time = 0

        self.alert_duration = 2   # seconds
        self.cooldown = 3         # seconds

        # 🔥 NEW: track sound state
        self.sound_playing = False

    def play_sound(self):

        try:
            self.sound_playing = True

            winsound.PlaySound(
                "assets/sounds/alert.wav",
                winsound.SND_FILENAME | winsound.SND_ASYNC
            )

        except Exception as e:
            print("ALERT SOUND ERROR:", e)

    def stop_sound(self):
        # 🔥 FORCE STOP SOUND
        winsound.PlaySound(None, winsound.SND_PURGE)
        self.sound_playing = False

    def trigger_alert(self):

        current_time = time.time()

        # cooldown check
        if current_time - self.last_trigger_time < self.cooldown:
            return

        self.active = True
        self.last_trigger_time = current_time

        # 🔥 prevent multiple threads
        if not self.sound_playing:
            threading.Thread(target=self.play_sound).start()

    def reset_alert(self):

        self.active = False

        # 🔥 STOP SOUND WHEN RESET
        if self.sound_playing:
            self.stop_sound()

    def update(self):

        if self.active:
            if time.time() - self.last_trigger_time > self.alert_duration:
                self.active = False

                # 🔥 STOP SOUND AFTER DURATION
                if self.sound_playing:
                    self.stop_sound()

    def is_active(self):
        return self.active