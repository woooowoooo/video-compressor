# Video Compression
We use incremental SVD to compress the first 100 frames (~4 seconds) of Rick Astley's hit single "Never Gonna Give You Up".
We start by using `yt-dlp` to download the video from [YouTube](https://www.youtube.com/watch?v=dQw4w9WgXcQ).
We will start with 720p video for easy downscaling:
```
609 mp4   1280x720    25    │ ~ 26.62MiB  1048k m3u8  │ vp09.00.31.08  1048k video only
```