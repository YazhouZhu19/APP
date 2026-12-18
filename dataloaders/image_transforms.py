"""Joint 2D image and mask augmentation for APP.

Adapted from YazhouZhu19/RPT (dataloaders/image_transforms.py), which
credits Ouyang et al. for the original transforms.
"""

import cv2
import numpy as np
from scipy.ndimage import map_coordinates


class RandomAffine:
    """Rotate, translate, shear and scale all channels of a slice together."""

    def __init__(self, rotation_range, translation_range, shear_range,
                 zoom_range, zoom_keep_aspect=True, order=3):
        self.rotation = rotation_range
        self.translation = translation_range
        self.shear = shear_range
        self.zoom = zoom_range
        self.keep_aspect = zoom_keep_aspect
        self.order = order

    def __call__(self, image):
        height, width = image.shape[:2]
        center = (width / 2, height // 2)
        angle = np.random.uniform(-self.rotation, self.rotation)
        tx, ty = (np.random.uniform(-v, v) for v in self.translation)
        theta = np.deg2rad(np.random.uniform(-self.shear, self.shear))
        sx = np.random.uniform(*self.zoom)
        sy = sx if self.keep_aspect else np.random.uniform(*self.zoom)

        rotate = np.vstack((cv2.getRotationMatrix2D(center, angle, 1), [0, 0, 1]))
        translate = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]])
        shear = np.array([[1, -np.sin(theta), 0], [0, np.cos(theta), 0], [0, 0, 1]])
        scale = np.array([[sx, 0, (1 - sx) * center[0]],
                          [0, sy, (1 - sy) * center[1]]])
        matrix = scale @ (shear @ (translate @ rotate))
        return cv2.warpAffine(image, matrix.astype(np.float32), (width, height),
                              flags=self.order).reshape(image.shape)


class ElasticTransform:
    """Sample one smooth displacement field and share it across channels."""

    def __init__(self, alpha, sigma, order=1):
        self.alpha = alpha
        self.sigma = sigma
        self.order = order

    def __call__(self, image):
        kernel = int(4 * self.sigma) | 1

        def displacement():
            noise = np.random.rand(*image.shape[:2]) * 2 - 1
            smooth = cv2.GaussianBlur(noise, (kernel, kernel), self.sigma)
            return (smooth * self.alpha).astype(np.float32)[..., None]

        dx, dy = displacement(), displacement()
        y, x, channel = np.indices(image.shape)
        return map_coordinates(image, (y + dy, x + dx, channel),
                               order=self.order, mode="reflect")
