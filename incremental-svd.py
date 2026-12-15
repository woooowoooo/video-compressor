import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

# matplotlib
plt.rcParams["font.family"] = "Atkinson Hyperlegible"
plt.rcParams["savefig.dpi"] = 300

# Display frame
def display_frame(frame_col, colormap):
	reshaped = frame_col.reshape(120, 160)
	# plt.imsave("frame-test.png", reshaped, cmap=colormap)
	plt.imshow(reshaped, cmap=colormap)
	plt.show(block=True)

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
print(U[:, 0])
# for i in range(10):
# 	display_frame(U[:, i], "RdBu_r")

# Plot SVD values
fig, ax = plt.subplots(1, 1, figsize=(10, 5))
ax.semilogy(S, "ko", ms=3)
ax.set_title("Singular values in SVD decomp of frames")
ax.set_xlabel("Basis image")
ax.set_ylabel("Singular values")
ax.grid(which="both")
fig.savefig("full-svd.png")

# Keep only top n basis images
rank = 10 # Just for fun
frames_fsvd = U[:, :rank] @ np.diag(S[:rank]) @ V[:rank]
output_fsvd = frames_fsvd.T.reshape(100, 120, 160)
output_fsvd = np.clip(output_fsvd, 0, 255).astype(np.uint8)

# Write video
fourcc = cv.VideoWriter_fourcc(*"FFV1")
writer = cv.VideoWriter("output-full-svd.mkv", fourcc, 25, (160, 120), isColor=False)
for frame in output_fsvd:
	writer.write(frame)