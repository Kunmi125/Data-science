import easyocr
import cv2

data = cv2.imread("text image.png")

reader1 = easyocr.Reader( lang_list = ["en"])  # Helps detect texts in image
result = reader1.readtext("text image.png")

for text in result:
    print(text)
