import cv2
import matplotlib.pyplot as plt

def prepare_photo(photo):
    image = cv2.resize(photo, (32, 32))
    image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    image = cv2.GaussianBlur(image, (5, 5), 0)
    image = cv2.Canny(image,50,100)
    return image