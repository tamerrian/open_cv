import cv2
import sys

# Загружаем классификатор
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Открываем основную веб-камеру (индекс 0)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Ошибка: не удаётся подключиться к веб-камере.")
    print("Убедитесь, что камера подключена и не используется другой программой.")
    sys.exit(1)

print("Веб-камера запущена. Смотрите в камеру. Нажмите 'q' для выхода.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Ошибка чтения кадра с камеры.")
        break

    # Переводим кадр в серый
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Обнаруживаем лица
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    # Рисуем зелёные прямоугольники вокруг лиц
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Подпись с количеством обнаруженных лиц
    cv2.putText(frame, f'Faces detected: {len(faces)}',
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow('Face Detection - Realtime', frame)

    # Выход по нажатию 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Камера отключена.")
