import cv2
import sys

# Загружаем классификатор
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Открываем видеофайл
cap = cv2.VideoCapture('sample.mp4')

if not cap.isOpened():
    print("Ошибка: файл 'sample.mp4' не найден или не удаётся открыть.")
    sys.exit(1)

frame_count = 0

print("Воспроизведение видео с определением лиц. Нажмите 'q' для выхода.")

while True:
    ret, frame = cap.read()

    # Если кадры закончились — выходим
    if not ret:
        print("Видео закончилось.")
        break

    frame_count += 1

    # Переводим кадр в серый
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Обнаруживаем лица на каждом кадре
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    # Рисуем зелёные прямоугольники (BGR: 0, 255, 0 = зелёный)
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Выводим количество лиц и номер кадра на экран
    cv2.putText(frame, f'Faces: {len(faces)}  Frame: {frame_count}',
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow('Face Detection - Video', frame)

    # Нажмите 'q' для выхода
    if cv2.waitKey(25) & 0xFF == ord('q'):
        print("Остановлено пользователем.")
        break

cap.release()
cv2.destroyAllWindows()
print(f"Обработано кадров: {frame_count}")
