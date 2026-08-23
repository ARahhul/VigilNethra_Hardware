#!/usr/bin/env python3
"""Draw detected corners (color-coded by detection order via OpenCV's
built-in gradient) on a few L/R pairs so orientation/order can be
visually confirmed rather than inferred from stats alone."""
import cv2

BOARD_COLS = 8
BOARD_ROWS = 6
CORNER_FLAGS = cv2.CALIB_CB_ACCURACY

for idx in [0, 8, 15]:
    for side in ["L", "R"]:
        path = f"calib_pairs/chessboard-{side}{idx}.png"
        img = cv2.imread(path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCornersSB(gray, (BOARD_COLS, BOARD_ROWS), flags=CORNER_FLAGS)
        if ret:
            cv2.drawChessboardCorners(img, (BOARD_COLS, BOARD_ROWS), corners, ret)
            # mark corner 0 explicitly with a big circle + label so orientation is unambiguous
            c0 = tuple(corners[0].ravel().astype(int))
            cv2.circle(img, c0, 8, (0, 0, 255), 2)
            cv2.putText(img, "0", (c0[0] + 10, c0[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        out = f"annotated_{side}{idx}.png"
        cv2.imwrite(out, img)
        print(f"wrote {out} (detected={ret})")
