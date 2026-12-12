import cv2
import easyocr

reader = easyocr.Reader(["en"])
video = cv2.VideoCapture("split-flap-my-version.mp4")


while video.isOpened():
    success, frame = video.read()
    print(reader.readtext(frame, detail=0))
    success, frame = video.read()

video.release()