#!/usr/bin/env python3
import sys

import cv2
import numpy as np


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit("usage: register_capture.py <reference> <capture> <output>")

    reference = cv2.imread(sys.argv[1], cv2.IMREAD_COLOR)
    capture = cv2.imread(sys.argv[2], cv2.IMREAD_COLOR)
    if reference is None:
        raise SystemExit(f"cannot read reference image: {sys.argv[1]}")
    if capture is None:
        raise SystemExit(f"cannot read capture image: {sys.argv[2]}")

    orb = cv2.ORB_create(nfeatures=5000)
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    capture_gray = cv2.cvtColor(capture, cv2.COLOR_BGR2GRAY)
    reference_points, reference_descriptors = orb.detectAndCompute(reference_gray, None)
    capture_points, capture_descriptors = orb.detectAndCompute(capture_gray, None)
    if reference_descriptors is None or capture_descriptors is None:
        raise SystemExit("cannot extract registration features")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = matcher.knnMatch(capture_descriptors, reference_descriptors, k=2)
    good = [left for left, right in matches if left.distance < 0.75 * right.distance]
    if len(good) < 8:
        raise SystemExit("not enough matching features")

    capture_coordinates = [
        capture_points[match.queryIdx].pt for match in good
    ]
    reference_coordinates = [
        reference_points[match.trainIdx].pt for match in good
    ]
    transform, inliers = cv2.findHomography(
        np.asarray(capture_coordinates, dtype=np.float32),
        np.asarray(reference_coordinates, dtype=np.float32),
        cv2.RANSAC,
        5.0,
    )
    if transform is None or inliers is None or int(inliers.sum()) < 8:
        raise SystemExit("cannot estimate capture transform")

    registered = cv2.warpPerspective(
        capture,
        transform,
        (reference.shape[1], reference.shape[0]),
        flags=cv2.INTER_LANCZOS4,
    )
    if not cv2.imwrite(sys.argv[3], registered):
        raise SystemExit(f"cannot write registered image: {sys.argv[3]}")


if __name__ == "__main__":
    main()
