import sys
import os

# Add project root to path
sys.path.append(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

from src.utils.alert_manager import AlertManager

alert = AlertManager()
alert.trigger_alert()

input("Press Enter to exit...")