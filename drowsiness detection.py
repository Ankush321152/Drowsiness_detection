import cv2
import os
import torch
import torch.nn as nn
from torchvision import transforms
from pygame import mixer
import time

# --- Corrected PyTorch Model Definition (must match the trained model) ---
class DrowsinessNet(nn.Module):
    def __init__(self):
        super(DrowsinessNet, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # FIX: Proper downsampling

            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # FIX: Proper downsampling

            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # FIX: Proper downsampling

            nn.Dropout(0.25)
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(576, 128), # FIX: Adjusted linear layer input size (64*3*3)
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

# --- Main Application ---
mixer.init()
# Get the absolute path to the directory where the script is located
script_dir = os.path.dirname(os.path.abspath(__file__)) 
# Join that path with the filename to create a full path
sound_path = os.path.join(script_dir, 'alarm.wav')

# Load the sound using the full path
sound = mixer.Sound(sound_path)

# Make sure the path to Haar Cascade files is correct
face_cascade_path = r'haar cascade files\haarcascade_frontalface_alt.xml'
leye_cascade_path = r'haar cascade files\haarcascade_lefteye_2splits.xml'
reye_cascade_path = r'haar cascade files\haarcascade_righteye_2splits.xml'

face = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml')
leye = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_lefteye_2splits.xml')
reye = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_righteye_2splits.xml')


# Load the PyTorch model
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = DrowsinessNet()
model.load_state_dict(torch.load('models/pytorch_cnn_drowsiness.pth', map_location=device))
model.to(device)
model.eval() # Set model to evaluation mode

# Define image transformation for prediction
preprocess = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

lbl=['Close','Open']
path = os.getcwd()
cap = cv2.VideoCapture(0)
font = cv2.FONT_HERSHEY_COMPLEX_SMALL
score=0
thicc=2

while(True):
    ret, frame = cap.read()
    if not ret:
        break
    height,width = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face.detectMultiScale(gray,minNeighbors=5,scaleFactor=1.1,minSize=(25,25))
    left_eye = leye.detectMultiScale(gray)
    right_eye =  reye.detectMultiScale(gray)

    cv2.rectangle(frame, (0,height-50) , (200,height) , (0,0,0) , thickness=cv2.FILLED )

    for (x,y,w,h) in faces:
        cv2.rectangle(frame, (x,y) , (x+w,y+h) , (100,100,100) , 1 )

    def predict_eye(eye_img):
        # Convert single-channel grayscale to 3-channel for ToTensor
        eye_img_gray = cv2.cvtColor(eye_img, cv2.COLOR_GRAY2BGR)
        eye_img = cv2.resize(eye_img, (24, 24))
        eye_img_tensor = preprocess(eye_img).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(eye_img_tensor)
            _, prediction = torch.max(outputs, 1)
        return prediction.item()

    # Predictions for the current frame
    lpred_val = 1 # Default to 'Open'
    rpred_val = 1 # Default to 'Open'

    for (x,y,w,h) in right_eye:
        r_eye=gray[y:y+h,x:x+w]
        rpred_val = predict_eye(r_eye)
        break # Process only the first detected eye

    for (x,y,w,h) in left_eye:
        l_eye=gray[y:y+h,x:x+w]
        lpred_val = predict_eye(l_eye)
        break # Process only the first detected eye

    # Assuming class 0 is 'Closed' and class 1 is 'Open'
    if(rpred_val == 0 and lpred_val == 0):
        score=score+1
        cv2.putText(frame,"Closed",(10,height-20), font, 1,(255,255,255),1,cv2.LINE_AA)
    else:
        score=score-1
        cv2.putText(frame,"Open",(10,height-20), font, 1,(255,255,255),1,cv2.LINE_AA)

    if(score<0):
        score=0
    cv2.putText(frame,'Score:'+str(score),(100,height-20), font, 1,(255,255,255),1,cv2.LINE_AA)

    if(score>15):
        #person is drowsy so we beep the alarm
        try:
            sound.play()
        except:
            pass
        if(thicc<16):
            thicc= thicc+2
        else:
            thicc=thicc-2
            if(thicc<2):
                thicc=2
        cv2.rectangle(frame,(0,0),(width,height),(0,0,255),thicc)

    cv2.imshow('frame',frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()