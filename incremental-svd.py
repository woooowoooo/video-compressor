import cv2 as cv
import numpy as np

# Read frames
input = cv.VideoCapture("input.mkv")
frames = np.zeros((100, 120 * 160))
for i in range(100):
	_, frame = input.read()
	frame_col = frame[:, :, 1].reshape(-1) # ::1 to reduce BGR to lightness only, reshape brings it down to 1D
	frames[i] = frame_col
frame_test = frame_col.reshape(120, 160, 1)
frame_test = cv.applyColorMap(frame_test, cv.COLORMAP_INFERNO)
cv.putText(frame_test, "Amogus", (10, 110), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255))
cv.imwrite("frame-test.png", frame_test)
# cv.imshow("amogus", frame_test)
# cv.waitKey(0)