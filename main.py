import cv2
import numpy as np
import tensorflow as tf

#Load trained model
model = tf.keras.models.load_model("model/recycle_model.keras")

#Class names
class_names = ["non-recyclable","recycle"]

#Open camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open camera")
    exit()

while True:
    ret,frame = cap.read()

    if not ret:
        print("Failed to grab frame")

    #Prepare image for model
    img = cv2.resize(frame, (224,224))
    img = np.expand_dims(img, axis=0)

    #Predict
    prediction = model.predict(img, verbose=0)[0][0]

    if prediction > 0.5:
        label = "Recycle"
        confidence = prediction * 100
    else:
        label = "Non-recyclable"
        confidence = (1 - prediction) * 100

    text = f"{label}: {confidence:.2f}%"

    cv2.putText(
        frame,
        text,
        (30,50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow("Recyclable AI", frame)

    #Press q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()