import cv2 as cv
import numpy as np

# Read frames
input = cv.VideoCapture("input.mkv")
frames = np.zeros((100, 192 * 144))
for i in range(100):
	_, frame = input.read()
	frame_col = frame[:, :, 1].reshape(-1)
	frames[i] = frame_col
frame_test = frame_col.reshape(144, 192, 1)
frame_test = np.repeat(frame_test, 3, axis=2)
cv.putText(frame_test, "Amogus", (10, 100), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255))
cv.imwrite("frame-test.png", frame_test)
# cv.imshow("amogus", frame_test)
# cv.waitKey(0)