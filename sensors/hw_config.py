"""Every pin and port for the SIM module, GPS and impact switches."""

# The Pi Zero 2 W has ONE header UART (GPIO14 = TX pin 8, GPIO15 = RX pin 10).
# 2026-12-21: the GPS is on it, so the SIM module goes through a USB-serial
# adapter (CP2102) when it is added. Swap the two ports if that changes.
SIM_PORT = "/dev/ttyUSB0"
SIM_BAUD = None            # None = find it automatically

# GPS on the header UART: GPS TX -> Pi pin 10 (RX), GPS RX -> Pi pin 8 (TX)
GPS_PORT = "/dev/serial0"
GPS_BAUD = 9600            # NEO-6M / 7M / 8M default

# Switch name -> BCM GPIO number. COM to the GPIO, NO to GND.
SWITCHES = {
    "front": 17,   # pin 11
    "back": 27,    # pin 13
    "left": 22,    # pin 15
    "right": 23,   # pin 16
}
