import cv2
import numpy as np
import streamlink
import subprocess
import threading
import time

W, H = 1920, 1080
running = True

latest_frame = None
latest_lock = threading.Lock()
new_frame_count = 0

def open_stream_fd(channel: str):
    s = streamlink.Streamlink()
    s.set_option("hls-live-edge", 1)
    s.set_option("hls-segment-attempts", 3)
    s.set_option("hls-segment-timeout", 6)
    s.set_option("stream-segment-threads", 2)

    streams = s.streams(f"https://twitch.tv/{channel}")
    if not streams:
        raise RuntimeError("No streams found")

    # Prefer a 60fps rendition if present
    stream = streams.get("1080p60") or streams.get("720p60") or streams.get("720p") or streams["best"]
    return stream.open()

def start_ffmpeg():
    cmd = [
        "ffmpeg", "-loglevel", "error",
        "-f", "mpegts", "-i", "pipe:0",
        "-fflags", "nobuffer",
        "-flags", "low_delay",
        "-vf", f"scale={W}:{H}:flags=fast_bilinear",
        "-pix_fmt", "bgr24",
        "-f", "rawvideo", "pipe:1",
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)

def pump(stream_fd, ff):
    global running
    try:
        while running:
            chunk = stream_fd.read(64 * 1024)
            if chunk:
                ff.stdin.write(chunk)
            else:
                time.sleep(0.005)
    except Exception:
        running = False

def read_exact(pipe, n):
    data = bytearray()
    while running and len(data) < n:
        part = pipe.read(n - len(data))
        if not part:
            return b""
        data.extend(part)
    return bytes(data)

def decode(ff):
    global running, latest_frame, new_frame_count
    frame_bytes = W * H * 3

    while running:
        raw = read_exact(ff.stdout, frame_bytes)
        if not raw:
            time.sleep(0.001)
            continue

        frame = np.frombuffer(raw, np.uint8).reshape((H, W, 3))

        with latest_lock:
            latest_frame = frame
            new_frame_count += 1

def display():
    global running, new_frame_count

    # measure how many *new frames* arrive per second
    last_stat_t = time.time()
    last_new_count = 0

    # pace display to ~60Hz so you don't spam imshow with the same frame
    target_dt = 1.0 / 60.0
    next_t = time.time()

    last_shown = None

    while running:
        now = time.time()
        if now < next_t:
            time.sleep(next_t - now)
        next_t += target_dt

        with latest_lock:
            frame = latest_frame
            count = new_frame_count

        if frame is not None:
            # This will display the newest decoded frame; if no new one arrived since last tick,
            # it simply repeats the last frame (as any video player would).
            cv2.imshow("Near-live normalized (paced 60Hz)", frame)
            last_shown = frame

        if cv2.waitKey(1) & 0xFF == 27:
            running = False
            break

        if time.time() - last_stat_t >= 1.0:
            print("New decoded frames/sec:", count - last_new_count)
            last_new_count = count
            last_stat_t = time.time()

def main():
    global running
    channel = "lcs"  # change me

    stream_fd = open_stream_fd(channel)
    ff = start_ffmpeg()

    threading.Thread(target=pump, args=(stream_fd, ff), daemon=True).start()
    threading.Thread(target=decode, args=(ff,), daemon=True).start()
    display()

    running = False
    try:
        ff.terminate()
    except Exception:
        pass
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
