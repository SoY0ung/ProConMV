from pathlib import Path
from typing import Union

import cv2
import numpy as np


def preprocess_image(image_path: Union[str, Path], sigmaX: float = 15) -> np.ndarray:
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"wrong {image_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mask = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) > 7
    if mask.any():
        img = img[np.ix_(mask.any(axis=1), mask.any(axis=0))]

    img = cv2.resize(img, (1280, 1280))
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX)
    preprocessed_img = cv2.addWeighted(img, 4, blurred, -4, 128)
    return preprocessed_img
