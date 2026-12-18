import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

# matplotlib
plt.rcParams["font.family"] = "Atkinson Hyperlegible"
plt.rcParams["savefig.dpi"] = 300

WIDTH = 160
HEIGHT = 120
FRAMES = 100

# Display frame
def display_frame(frame_col, colormap, path):
	reshaped = frame_col.reshape(HEIGHT, WIDTH)
	plt.imsave(path, reshaped, cmap=colormap)
	# plt.imshow(reshaped, cmap=colormap)
	# plt.show(block=True)

# Read frames
input = cv.VideoCapture("input.mkv")
frames = np.zeros((HEIGHT * WIDTH, FRAMES))
for i in range(FRAMES):
	_, frame = input.read()
	frame_col = frame[:, :, 1].reshape(-1) # ::1 to reduce BGR to lightness only, reshape brings it down to 1D
	frames[:, i] = frame_col
print(f"Frames shape: {frames.shape}")

# Compute whole SVD
U_full, S_full, VT_full = np.linalg.svd(frames, full_matrices=False)
print(f"U: {U_full.shape}, S: {S_full.shape}, V^T: {VT_full.shape}")
# print(U_full[:, 0])
for i in range(5):
	display_frame(U_full[:, i], "RdBu_r", f"output/basis-{i}.png")

# Plot SVD values
fig, ax = plt.subplots(1, 1, figsize=(6, 3.5), layout="constrained")
ax.semilogy(S_full, "ko", ms=2)
ax.set_title("Singular values in SVD decomp of frames")
ax.set_xlabel("Basis image")
ax.set_ylabel("Singular values (log)")
ax.grid(which="both")
fig.savefig("output/full-svd.png")

# Truncate
RANK = FRAMES # FRAMES = 100 = no truncation
frames_fsvd = U_full[:, :RANK] @ np.diag(S_full[:RANK]) @ VT_full[:RANK] # Truncate to RANK-th basis image

# Write to video
output_fsvd = frames_fsvd.T.reshape(FRAMES, HEIGHT, WIDTH)
output_fsvd = np.clip(output_fsvd, 0, 255).astype(np.uint8)
fourcc = cv.VideoWriter_fourcc(*"FFV1")
writer_full = cv.VideoWriter(f"output/rickroll-{RANK}-full-svd.mkv", fourcc, 25, (WIDTH, HEIGHT), isColor=False)
for frame in output_fsvd:
	writer_full.write(frame)

# Incremental SVD
# Irl "frames" could be too large to handle so this would really be done in the input.read() loop
BATCH_SIZE = 10
blocks = frames.T.reshape(-1, BATCH_SIZE, HEIGHT * WIDTH).transpose(0, 2, 1)
U_A, S_A, VT_A = np.linalg.svd(blocks[0], full_matrices=False)

for block in blocks[1:]: # First block already done
	# Project new frames onto current basis
	M = U_A.T @ block

	# Compute QR decomposition of new part
	P = block - U_A @ M
	Q_P, R_P = np.linalg.qr(P)

	# Join new with old
	K = np.block([
		[np.diag(S_A), M],
		[np.zeros((BATCH_SIZE, S_A.shape[0])), R_P]
	])
	U_K, S_K, VT_K = np.linalg.svd(K)

	# Update factors
	U_A = np.block([U_A, Q_P]) @ U_K
	S_A = S_K
	VT_A = (np.block([
		[VT_A.T, np.zeros((VT_A.T.shape[0], BATCH_SIZE))],
		[np.zeros((BATCH_SIZE, VT_A.T.shape[1])), np.eye(BATCH_SIZE)]
	]) @ VT_K.T).T

	# Truncate
	U_A = U_A[:, :RANK]
	S_A = S_A[:RANK]
	VT_A = VT_A[:RANK]
	print(f"U: {U_A.shape}, S: {S_A.shape}, V^T: {VT_A.shape}, M: {M.shape}, P: {P.shape}, QP: {Q_P.shape}, RP: {R_P.shape}")

frames_A = U_A[:, :RANK] @ np.diag(S_A[:RANK]) @ VT_A[:RANK]
print(np.allclose(frames, frames_A)) # TRUE if not truncated, FALSE if truncated

# Write video
output_A = frames_A.T.reshape(FRAMES, HEIGHT, WIDTH)
output_A = np.clip(output_A, 0, 255).astype(np.uint8)
writer_A = cv.VideoWriter(f"output/rickroll-{RANK}-batched-svd.mkv", fourcc, 25, (WIDTH, HEIGHT), isColor=False)
for frame in output_A:
	writer_A.write(frame)