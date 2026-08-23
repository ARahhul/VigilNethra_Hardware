#!/usr/bin/env python3
"""Quantify rectification quality: match ORB features between the two
already-rectified images, use RANSAC on the fundamental matrix to reject
false matches (critical here since a checkerboard's repetitive pattern
causes many false ORB matches between visually-identical-but-physically-
different corners), then measure the vertical (y) offset of the
surviving geometric inliers. Correct rectification means matched
physical points should land on the same row -- inlier mean/median
vertical offset near 0 confirms it."""
import cv2
import numpy as np

rect_l = cv2.imread("rectified_L.png", cv2.IMREAD_GRAYSCALE)
rect_r = cv2.imread("rectified_R.png", cv2.IMREAD_GRAYSCALE)

orb = cv2.ORB_create(nfeatures=1000)
kp_l, des_l = orb.detectAndCompute(rect_l, None)
kp_r, des_r = orb.detectAndCompute(rect_r, None)
print(f"Keypoints: L={len(kp_l)}, R={len(kp_r)}")

bf = cv2.BFMatcher(cv2.NORM_HAMMING)
raw_matches = bf.knnMatch(des_l, des_r, k=2)

# Lowe's ratio test
good = []
for pair in raw_matches:
    if len(pair) == 2:
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good.append(m)
print(f"After ratio test: {len(good)} matches")

if len(good) < 8:
    print("Too few matches after ratio test to run RANSAC reliably.")
else:
    pts_l = np.float32([kp_l[m.queryIdx].pt for m in good])
    pts_r = np.float32([kp_r[m.trainIdx].pt for m in good])

    F, mask = cv2.findFundamentalMat(pts_l, pts_r, cv2.FM_RANSAC, 3.0, 0.99)
    mask = mask.ravel().astype(bool)
    inlier_pts_l = pts_l[mask]
    inlier_pts_r = pts_r[mask]
    print(f"RANSAC inliers: {mask.sum()}/{len(good)}")

    y_offsets = inlier_pts_l[:, 1] - inlier_pts_r[:, 1]
    print(f"\nVertical offset (L.y - R.y) over {len(y_offsets)} RANSAC-inlier matches:")
    print(f"  mean:   {y_offsets.mean():.2f}px")
    print(f"  median: {np.median(y_offsets):.2f}px")
    print(f"  std:    {y_offsets.std():.2f}px")
    print(f"  min/max: {y_offsets.min():.2f} / {y_offsets.max():.2f}px")
    print(f"  |offset|>3px: {np.sum(np.abs(y_offsets) > 3)}/{len(y_offsets)}")

    inlier_matches = [m for m, keep in zip(good, mask) if keep]
    match_img = cv2.drawMatches(rect_l, kp_l, rect_r, kp_r, inlier_matches, None,
                                 flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite("rectified_matches_inliers.png", match_img)
    print("Wrote rectified_matches_inliers.png")
