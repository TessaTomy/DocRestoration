import random
import unicodedata
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from jiwer import cer

CLEAN = Path("data/clean")
TEXT = Path("data/text")
DEGRADED = Path("data/degraded")
CONFIG = "--tessdata-dir best --psm 6"
CHILLUS = {"ണ": "ൺ", "ന": "ൻ", "ര": "ർ", "ല": "ൽ", "ള": "ൾ", "ക": "ൿ"}


def fade(img):
    alpha = random.uniform(0.4, 0.7)
    paper = np.full_like(img, (190, 220, 235))
    return cv2.addWeighted(img, alpha, paper, 1 - alpha, 0)


def stains(img):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.float32)
    for _ in range(random.randint(3, 8)):
        centre = (random.randrange(w), random.randrange(h))
        radius = random.randint(w // 30, w // 8)
        cv2.circle(mask, centre, radius, random.uniform(0.3, 0.7), -1)
    mask = cv2.GaussianBlur(mask, (0, 0), w / 60)[..., None]
    brown = np.array((60, 110, 150), np.float32)
    return (img * (1 - mask) + brown * mask).astype(np.uint8)


def noise(img):
    img = cv2.GaussianBlur(img, (3, 3), 0)
    grain = np.random.normal(0, random.uniform(8, 20), img.shape)
    return np.clip(img + grain, 0, 255).astype(np.uint8)


def tear(img):
    h, w = img.shape[:2]
    y = random.randint(h // 4, 3 * h // 4)
    points = []
    for x in range(0, w + 40, 40):
        y += random.randint(-20, 20)
        points.append((x, y))
    out = img.copy()
    cv2.polylines(out, [np.array(points)], False, (90, 100, 110),
                  random.randint(3, 7))
    return out


def read_text(img):
    return pytesseract.image_to_string(img, lang="mal+eng", config=CONFIG)


def normalise(text):
    text = unicodedata.normalize("NFC", text)
    for base, chillu in CHILLUS.items():
        text = text.replace(base + "\u0d4d\u200d", chillu)
    text = text.replace("\u200c", "").replace("\u200d", "")
    return " ".join(text.split())


def main():
    random.seed(42)
    np.random.seed(42)
    DEGRADED.mkdir(parents=True, exist_ok=True)
    for path in sorted(CLEAN.glob("*.png")):
        clean = cv2.imread(str(path))
        if clean.shape[1] < 1000:
            clean = cv2.resize(clean, None, fx=3, fy=3,
                               interpolation=cv2.INTER_CUBIC)
        bad = noise(tear(stains(fade(clean))))
        cv2.imwrite(str(DEGRADED / path.name), bad)

        truth = normalise((TEXT / f"{path.stem}.txt").read_text("utf-8"))
        before = cer(truth, normalise(read_text(clean)))
        after = cer(truth, normalise(read_text(bad)))
        print(f"{path.name}: clean CER {before:.2%}, degraded CER {after:.2%}")


if __name__ == "__main__":
    main()
