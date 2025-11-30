import random
import numpy as np
import torch
import cv2

class OneOf:
    def __init__(self, transforms, p=0.5):
        self.transforms = transforms
        self.p = p
        self.state = {"p": 0, "t": None}

    def randomize(self):
        self.state["p"] = random.random()
        self.state["t"] = random.choice(self.transforms)
        self.state["t"].p = 1  # Force transform

    def __call__(self, img):
        self.randomize()
        if self.state["p"] < self.p:
            return self.state["t"](img)
        return img


class Crop:
    def __init__(self, output_size):
        self.output_size = (output_size, output_size) if isinstance(output_size, int) else output_size

    def __call__(self, img):
        h, w = img.shape[:2]
        th, tw = self.output_size
        if h == th and w == tw:
            return img
        i = random.randint(0, h - th)
        j = random.randint(0, w - tw)
        return img[i:i + th, j:j + tw]


class Resize:
    def __init__(self, size):
        self.size = size  # (H, W)

    def __call__(self, img):
        return cv2.resize(img, (self.size[1], self.size[0]))


class Flip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            return np.flip(img, axis=1).copy()  # Horizontal flip
        return img


class Rotate:
    def __init__(self, angles=(0, 90, 180, 270)):
        self.angles = angles

    def __call__(self, img):
        angle = random.choice(self.angles)
        if angle == 0:
            return img
        return np.rot90(img, k=angle // 90).copy()


class Normalize:
    def __init__(self, mean, std):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)

    def __call__(self, img):
        img = img.astype(np.float32)
        for c in range(3):
            img[c] = (img[c] - self.mean[c]) / self.std[c]
        return torch.from_numpy(img).float()


class ToTensor:
    def __call__(self, img):
        return torch.from_numpy(img).float()
