from src.builtin.mediapipe_builtin import LandmarkerLoader
from sklearn.linear_model import LogisticRegression
from src.features.extract import extract
import cv2
import numpy as np
import time

SZ=10
X,y=[],[]
model = LogisticRegression()
landmarkers = LandmarkerLoader()
def get_feature(frame):
    pose_res, hand_res, _ = landmarkers.detect(frame)
    return  extract(pose_res,hand_res)

    # left_hand_coords = np.zeros(63)
    # right_hand_coords = np.zeros(63)

    # if hand_res and hand_res.hand_landmarks:
    #     for hand_idx, hand_landmarks in enumerate(hand_res.hand_landmarks):
    #         handedness = hand_res.handedness[hand_idx][0].category_name

    #         coords = []
    #         for lm in hand_landmarks:
    #             coords.extend([lm.x, lm.y, lm.z])

    #         if handedness == "Left":
    #             left_hand_coords = np.array(coords)
    #         else:
    #             right_hand_coords = np.array(coords)

    # a = np.concatenate([left_hand_coords, right_hand_coords])

    # print(a.shape[0])
    # return a

cap = cv2.VideoCapture(0)
print('waiting')
time.sleep(1)
for i in range(SZ):
    print(i)
    ret,frame = cap.read()
    X.append(get_feature(frame))
    y.append(1)
    
print('waiting')
time.sleep(1)
for i in range(SZ):
    print(i)
    ret,frame = cap.read()
    X.append(get_feature(frame))
    y.append(2)

X*=200
y*=200

model.fit(X,y)
while cap.isOpened():
    ret,frame = cap.read()
    if not ret:
        break

    print(model.predict([get_feature(frame)])[0])
    cv2.imshow("test",frame)
    if cv2.waitKey(1) & 0xFF==ord('q'):
        break

cap.release()
cv2.destroyAllWindows()