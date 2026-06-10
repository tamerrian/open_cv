import cv2
import numpy as np
import sys
import os

# ──────────────────────────────────────────────
# Загружаем маску собаки (зелёный фон → прозрачность)
# ──────────────────────────────────────────────
MASK_PATH = 'dog_mask.png'   # <-- положите изображение рядом со скриптом

def load_dog_mask(path):
    """Читаем маску и убираем зелёный фон → получаем BGRA."""
    img = cv2.imread(path)
    if img is None:
        print(f"Ошибка: файл '{path}' не найден.")
        sys.exit(1)

    # Конвертируем в HSV для выделения зелёного цвета
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Диапазон зелёного (chroma key)
    lower_green = np.array([35, 80, 80])
    upper_green = np.array([85, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)

    # Создаём альфа-канал: зелёное = 0 (прозрачно), остальное = 255
    alpha = cv2.bitwise_not(green_mask)

    # Немного сглаживаем края маски
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0)

    # Добавляем альфа-канал к изображению
    bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = alpha

    return bgra


def overlay_mask(frame, mask_bgra, x, y, w, h):
    """
    Накладываем маску (BGRA) на кадр (BGR).
    x, y — верхний левый угол, w, h — желаемый размер.
    """
    # Масштабируем маску под размер лица
    resized = cv2.resize(mask_bgra, (w, h), interpolation=cv2.INTER_AREA)

    # Границы области вставки (обрезаем если выходит за кадр)
    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + w, frame.shape[1]), min(y + h, frame.shape[0])

    # Соответствующая область в маске
    rx1 = x1 - x
    ry1 = y1 - y
    rx2 = rx1 + (x2 - x1)
    ry2 = ry1 + (y2 - y1)

    if rx2 <= rx1 or ry2 <= ry1:
        return frame

    roi = frame[y1:y2, x1:x2]
    mask_roi = resized[ry1:ry2, rx1:rx2]

    # Альфа-смешение
    alpha_mask = mask_roi[:, :, 3:4] / 255.0
    alpha_bg   = 1.0 - alpha_mask

    for c in range(3):
        roi[:, :, c] = (alpha_mask[:, :, 0] * mask_roi[:, :, c] +
                        alpha_bg[:, :, 0]   * roi[:, :, c]).astype(np.uint8)

    frame[y1:y2, x1:x2] = roi
    return frame


# ──────────────────────────────────────────────
# Основная логика
# ──────────────────────────────────────────────
def main():
    dog_mask = load_dog_mask(MASK_PATH)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    # Определяем источник: аргумент командной строки или веб-камера
    source = sys.argv[1] if len(sys.argv) > 1 else 0
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("Ошибка: не удаётся открыть источник видео.")
        sys.exit(1)

    mode = "файл" if isinstance(source, str) else "камера"
    print(f"Режим: {mode}. Нажмите 'q' для выхода, 's' — сохранить скриншот.")

    shot_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        for (fx, fy, fw, fh) in faces:
            # Маска чуть шире лица и немного выше (чтобы уши попали на голову)
            scale_x = 1.5          # ширина маски = 150% ширины лица
            scale_y = 1.4          # высота маски = 140% высоты лица
            offset_y = -0.45       # сдвиг вверх на 45% высоты лица

            mw = int(fw * scale_x)
            mh = int(fh * scale_y)
            mx = fx - int((mw - fw) / 2)
            my = fy + int(fh * offset_y)

            frame = overlay_mask(frame, dog_mask, mx, my, mw, mh)

        cv2.imshow('Dog Mask Filter  |  q=выход  s=скриншот', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            shot_count += 1
            fname = f'screenshot_{shot_count}.jpg'
            cv2.imwrite(fname, frame)
            print(f"Сохранено: {fname}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
