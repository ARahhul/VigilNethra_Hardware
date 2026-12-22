"""Which USB hub port is the physically LEFT and RIGHT webcam.

Single source of truth -- every pipeline script imports LEFT_DEV/RIGHT_DEV
from here, so re-plugging the cameras is fixed in ONE place.

2026-12-10: SWAPPED to LEFT = hub port 1.3, RIGHT = hub port 1.2. Raw-frame
feature matching showed the camera on port 1.2 is now physically on the
right (every match shifted the wrong way), after the cameras were re-plugged.
2026-12-21: cameras re-plugged; raw-frame matching shows port 1.4 is now the
physical LEFT camera and port 1.2 the RIGHT one.
If the plugs are ever moved back, swap the two lines below -- record_session
refuses to record with a swapped pair, so a mistake here is caught, not silent.
"""
LEFT_DEV = "/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.4:1.0-video-index0"
RIGHT_DEV = "/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.2:1.0-video-index0"
