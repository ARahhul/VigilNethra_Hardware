#!/usr/bin/env python3
"""Sweep StereoBM parameters against the already-captured rectified pair
to find a working configuration, without re-capturing repeatedly."""
import cv2
import numpy as np

gray_l = cv2.cvtColor(cv2.imread("disparity_input_L.png"), cv2.COLOR_BGR2GRAY)
gray_r = cv2.cvtColor(cv2.imread("disparity_input_R.png"), cv2.COLOR_BGR2GRAY)

configs = [
    dict(blockSize=15, textureThreshold=10, uniquenessRatio=15, preFilterCap=31),  # original/default-ish
    dict(blockSize=15, textureThreshold=0, uniquenessRatio=5, preFilterCap=31),
    dict(blockSize=9, textureThreshold=0, uniquenessRatio=5, preFilterCap=31),
    dict(blockSize=21, textureThreshold=0, uniquenessRatio=5, preFilterCap=31),
    dict(blockSize=9, textureThreshold=0, uniquenessRatio=0, preFilterCap=63),
]

for cfg in configs:
    stereo = cv2.StereoBM_create(numDisparities=96, blockSize=cfg["blockSize"])
    stereo.setTextureThreshold(cfg["textureThreshold"])
    stereo.setUniquenessRatio(cfg["uniquenessRatio"])
    stereo.setPreFilterCap(cfg["preFilterCap"])
    disp = stereo.compute(gray_l, gray_r).astype(np.float32) / 16.0
    valid_frac = (disp > 0).mean() * 100
    print(f"{cfg}  -> valid: {valid_frac:.1f}%")
