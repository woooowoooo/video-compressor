# Video Compression
We use incremental SVD to compress the first 100 frames (4 seconds at 25 fps) of Rick Astley's hit single "Never Gonna Give You Up".

AI use statement: I have consulted Google search's built-in LLM for information on FFmpeg, NumPY, OpenCV, and SVD. Even then, all code is handwritten.

Author contributions statement: I did everything.

## Preprocessing
We start by using `yt-dlp` to download the video from [YouTube](https://www.youtube.com/watch?v=dQw4w9WgXcQ).
```bash
yt-dlp -F https://www.youtube.com/watch?v=dQw4w9WgXcQ
```
```
ID  EXT   RESOLUTION FPS CH │   FILESIZE    TBR PROTO │ VCODEC           VBR ACODEC [...]
─────────────────────────────────────────────────────────────────────────────────── [...]
[...]
609 mp4   1280x720    25    │ ~ 26.62MiB  1048k m3u8  │ vp09.00.31.08  1048k video only
[...]
```

We will start with 720p video for easy downscaling, using format 609 as VP9 is more efficient than H.264.
```bash
yt-dlp -f 609 https://www.youtube.com/watch?v=dQw4w9WgXcQ -o rickroll.mp4
```

We then skip frame 1 as it is black, crop out the 160px pillarboxes, scale the video down to 160×120, convert it to grayscale, and extract the first 100 frames.
As the color content is redundant, we store only one channel, and we want to do this losslessly, so we will use FFV1
```bash
ffmpeg -i rickroll.mp4 -vf "select=gte(n\,1),setpts=N/FRAME_RATE/TB,crop=960:720:160:0,scale=-2:120,format=gray" -frames:v 100 -c:v ffv1 -pix_fmt gray input.mkv
```

## Processing
We then load the video into a NumPy array of dimensions (160 * 120, 100) where the rows are each pixel and the columns are each frame.
Then, we take full and incremental SVDs of the frames matrix with different levels of truncation (1, 5, 10, and none), and we compare them.