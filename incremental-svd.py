import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

# matplotlib
plt.rcParams["font.family"] = "Atkinson Hyperlegible"
plt.rcParams["savefig.dpi"] = 300

# Read frames
input = cv.VideoCapture("input.mkv")
frames = np.zeros((120 * 160, 100))
for i in range(100):
	_, frame = input.read()
	frame_col = frame[:, :, 1].reshape(-1) # ::1 to reduce BGR to lightness only, reshape brings it down to 1D
	frames[:, i] = frame_col
print(f"Frames shape: {frames.shape}")

# Compute whole SVD
U, S, V = np.linalg.svd(frames, full_matrices=False)
print(f"U: {U.shape}, S: {S.shape}, V^T: {V.shape}")

# Plot SVD values
fig, ax = plt.subplots(1, 1, figsize=(10, 5))
ax.semilogy(S, "ko", ms=3)
ax.set_title("Singular values in SVD decomp of frames")
ax.set_xlabel("Component")
ax.set_ylabel("Singular values")
ax.grid(which="both")
plt.show()

# Frame test
frame_test = frame_col.reshape(120, 160, 1)
frame_test = cv.applyColorMap(frame_test, cv.COLORMAP_INFERNO)
cv.putText(frame_test, "Amogus", (10, 110), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255))
cv.imwrite("frame-test.png", frame_test)
# cv.imshow("amogus", frame_test)
# cv.waitKey(0)