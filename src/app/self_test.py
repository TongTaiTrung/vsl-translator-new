import numpy as np
from src.model.predict import VSLPredictor
from src.builtin.mediapipe_builtin import LandmarkerLoader
from src.features.frame import FRAME_SIZE, frame_padding
from src.features.extract import extract
import time

import cv2

predictor = VSLPredictor()
landmarkers = LandmarkerLoader()

cap = cv2.VideoCapture(0)
sequences = []
for i in range(30):
    ret, frame = cap.read()
    padded = frame_padding(frame)
    pose_res, hand_res, _ = landmarkers.detect(padded)
    features = extract(pose_res,hand_res)
    sequences.append(features)
    cv2.waitKey(66) # 30/1000
    cv2.imshow("its ok bro",padded)

sequences = np.array(sequences)

current = time.time()
res = predictor.predict_raw(sequences)
print(res)
print(time.time() - current) # milliseconds

landmarkers.close() 
cap.release()
cv2.destroyAllWindows()