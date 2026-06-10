import cv2
import numpy as np
import sys
import os

# =============================================
# УКАЖИТЕ ПУТИ ЗДЕСЬ
# =============================================
MASK_PATH  = 'dog_mask.png'          # путь к маске с зелёным фоном
INPUT_PATH = 'photo.jpg'  # путь к вашему фото
# =============================================

def load_dog_mask(path):
    img = cv2.imread(path)
    if img is None:
        print(f"Ошибка: файл маски '{path}' не найден.")
        sys.exit(1)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 80, 80])
    upper_green = np.array([85, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)

    alpha = cv2.bitwise_not(green_mask)
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0)

    bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = alpha
    return bgra


def overlay_mask(frame, mask_bgra, x, y, w, h):
    resized = cv2.resize(mask_bgra, (w, h), interpolation=cv2.INTER_AREA)

    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + w, frame.shape[1]), min(y + h, frame.shape[0])

    rx1 = x1 - x
    ry1 = y1 - y
    rx2 = rx1 + (x2 - x1)
    ry2 = ry1 + (y2 - y1)

    if rx2 <= rx1 or ry2 <= ry1:
        return frame

    roi = frame[y1:y2, x1:x2].copy()
    mask_roi = resized[ry1:ry2, rx1:rx2]

    alpha_mask = mask_roi[:, :, 3:4] / 255.0
    alpha_bg   = 1.0 - alpha_mask

    for c in range(3):
        roi[:, :, c] = (alpha_mask[:, :, 0] * mask_roi[:, :, c] +
                        alpha_bg[:, :, 0]   * roi[:, :, c]).astype(np.uint8)

    frame[y1:y2, x1:x2] = roi
    return frame


def apply_dog_mask_to_frame(frame, dog_mask, face_cascade):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )

    for (fx, fy, fw, fh) in faces:
        mw = int(fw * 1.5)
        mh = int(fh * 1.4)
        mx = fx - int((mw - fw) / 2)
        my = fy + int(fh * -0.45)
        frame = overlay_mask(frame, dog_mask, mx, my, mw, mh)

    return frame, len(faces)


def main():
    dog_mask = load_dog_mask(MASK_PATH)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    frame = cv2.imread(INPUT_PATH)
    if frame is None:
        print(f"Ошибка: не удаётся открыть фото '{INPUT_PATH}'")
        sys.exit(1)

    print(f"Фото загружено: {INPUT_PATH} ({frame.shape[1]}x{frame.shape[0]})")

    result, face_count = apply_dog_mask_to_frame(frame, dog_mask, face_cascade)
    print(f"Обнаружено лиц: {face_count}")

    name, ext = os.path.splitext(INPUT_PATH)
    output_path = f"{name}_dog{ext}"
    cv2.imwrite(output_path, result)
    print(f"Результат сохранён: {output_path}")

    max_display = 900
    h, w = result.shape[:2]
    if max(h, w) > max_display:
        scale = max_display / max(h, w)
        display = cv2.resize(result, (int(w * scale), int(h * scale)))
    else:
        display = result

    cv2.imshow('Dog Filter - Photo  (любая клавиша = закрыть)', display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
