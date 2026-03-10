import numpy as np 
import cv2
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, AveragePooling2D, Flatten, Dense, Dropout

# Load face detection model
face_cascade = cv2.CascadeClassifier('C:\\Users\\risha\\OneDrive\\Desktop\\SCT Project\\haarcascade_frontalface_alt.xml')

# Recreate facial expression recognition model architecture
model = Sequential([
    Conv2D(64, (5, 5), activation='relu', input_shape=(48, 48, 1)),
    MaxPooling2D(pool_size=(5, 5), strides=(2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    Conv2D(64, (3, 3), activation='relu'),
    AveragePooling2D(pool_size=(3, 3), strides=(2, 2)),
    Conv2D(128, (3, 3), activation='relu'),
    Conv2D(128, (3, 3), activation='relu'),
    AveragePooling2D(pool_size=(3, 3), strides=(2, 2)),
    Flatten(),
    Dense(1024, activation='relu'),
    Dropout(0.2),
    Dense(1024, activation='relu'),
    Dropout(0.2),
    Dense(7, activation='softmax')
])

# Load facial expression recognition model weights
model.load_weights('C:\\Users\\risha\\OneDrive\\Desktop\\SCT Project\\facial_expression_model_weights.h5')

# Initialize video capture from the default camera
video_capture = cv2.VideoCapture(0)

# Define emotions
emotions = ('angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral')

# Check if the camera is opened successfully
if not video_capture.isOpened():
    print("Error: Could not open camera.")
else:
    # Read frames from the camera
    while True:
        ret, img = video_capture.read()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
        for (x,y,w,h) in faces:
            cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)
            detected_face = img[int(y):int(y+h), int(x):int(x+w)] 
            detected_face = cv2.cvtColor(detected_face, cv2.COLOR_BGR2GRAY) 
            detected_face = cv2.resize(detected_face, (48, 48))
            img_pixels = np.expand_dims(detected_face, axis=0) / 255.0
            predictions = model.predict(img_pixels)
            max_index = np.argmax(predictions[0])
            emotion = emotions[max_index]
        
        # Print out predictions for debugging
            print(predictions)
            print(emotion)
        
        # Adjust thresholds for displaying emotions
            if max_index in [0, 1, 2] and predictions[0][max_index] > 0.5:
                cv2.putText(img, emotion, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    
    # Display the captured frame
            cv2.imshow('Camera', img)
    
    # Wait for 'q' key to exit
            if cv2.waitKey(1) & 0xFF == ord('q'): 
                break

# Release the camera and close all OpenCV windows
video_capture.release()
cv2.destroyAllWindows()
