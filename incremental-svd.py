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
U_full, S_full, V_full = np.linalg.svd(frames, full_matrices=False)
print(f"U: {U_full.shape}, S: {S_full.shape}, V^T: {V_full.shape}")
print(U_full[:, 0])
# for i in range(10):
# 	display_frame(U_full[:, i], "RdBu_r")

# Plot SVD values
fig, ax = plt.subplots(1, 1, figsize=(10, 5))
ax.semilogy(S_full, "ko", ms=3)
ax.set_title("Singular values in SVD decomp of frames")
ax.set_xlabel("Basis image")
ax.set_ylabel("Singular values")
ax.grid(which="both")
# fig.savefig("full-svd.png")

# Keep only top n basis images
rank = 10 # Just for fun
frames_fsvd = U_full[:, :rank] @ np.diag(S_full[:rank]) @ V_full[:rank]
output_fsvd = frames_fsvd.T.reshape(100, 120, 160)
output_fsvd = np.clip(output_fsvd, 0, 255).astype(np.uint8)

# Write video
fourcc = cv.VideoWriter_fourcc(*"FFV1")
writer = cv.VideoWriter("output-full-svd.mkv", fourcc, 25, (160, 120), isColor=False)
# for frame in output_fsvd:
# 	writer.write(frame)

# Incremental SVD Approach A
# Irl "frames" could be too large to handle so this would really be done in the input.read() loop
blocks = frames.reshape(-1, 120 * 160, 10) # 10 batches of 10 frames each
U_A, S_A, V_A = np.linalg.svd(blocks[0], full_matrices=False)
for block in blocks[1:]:
	# Project new frames onto current basis
	M = U_A.T @ block
	# Compute QR decomposition of new part
	P = block - U_A @ M
	Q_P, R_P = np.linalg.qr(P)
	# Join new with old
	K = np.bmat([[np.diag(S_A), M], [np.zeros((10, S_A.shape[0])), R_P]])
	U_K, S_K, V_K = np.linalg.svd(K)
	# Update factors
	U_A = np.bmat([U_A, Q_P]) @ U_K
	S_A = S_K
	V_A = np.bmat([[V_A, np.zeros((V_A.shape[0], 10))], [np.zeros((10, V_A.shape[1])), np.eye(10)]]) @ V_K
	print(U_A.shape, S_A.shape, V_A.shape, M.shape, P.shape, Q_P.shape, R_P.shape)

# Incremental SVD Approach B