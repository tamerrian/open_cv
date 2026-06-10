import cv2
import sys

# Загружаем предобученный классификатор Haar Cascade для лиц
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Читаем изображение
img = cv2.imread('sample.jpg')

if img is None:
    print("Ошибка: файл 'sample.jpg' не найден. Поместите изображение в ту же папку.")
    sys.exit(1)

# Конвертируем в оттенки серого (обязательно для алгоритма)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Обнаруживаем лица
# scaleFactor=1.1 — изображение уменьшается на 10% на каждом шаге пирамиды
# minNeighbors=5  — минимальное кол-во соседних прямоугольников для уверенного обнаружения
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

print(f"Обнаружено лиц: {len(faces)}")

# Рисуем синие прямоугольники вокруг каждого лица (BGR: 255, 0, 0 = синий)
for (x, y, w, h) in faces:
    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)

# Показываем результат
cv2.imshow('Face Detection - Photo', img)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Сохраняем результат
cv2.imwrite('result_photo.jpg', img)
print("Результат сохранён в 'result_photo.jpg'")
