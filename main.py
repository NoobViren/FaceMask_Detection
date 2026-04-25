import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load your trained model
model = load_model("mask_model.h5")

print("Model loaded successfully")

# Start webcam
cap = cv2.VideoCapture(0)

# Load face detector (Haar Cascade)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("Failed to grab frame")
        break

    # convert to grayscale (required for face detection)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    prev_label = None
    # draw rectangle around faces
    for (x, y, w, h) in faces:
    
      face = frame[y:y+h, x:x+w]   # define first

      face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

    # lower face focus
      h_face = face_gray.shape[0]
      face_gray = face_gray[h_face//2:, :]

      face_resized = cv2.resize(face_gray, (224, 224))
      face_resized = cv2.GaussianBlur(face_resized, (5,5), 0)
      face_normalized = face_resized.astype("float32") / 255.0

      face_input = np.reshape(face_normalized, (1, 224, 224, 1))

      pred = model.predict(face_input)

      current_label = "No Mask" if pred[0][0] > 0.7 else "Mask"

      label = current_label  # keep simple for now

      color = (0,255,0) if label=="Mask" else (0,0,255)

      cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
      cv2.putText(frame, label, (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
      print(pred[0][0]);
        

    cv2.imshow("Face Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()