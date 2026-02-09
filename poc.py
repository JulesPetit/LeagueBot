import cv2
import numpy as np
import streamlink
import subprocess
import threading
import time
from collections import deque

W, H = 1920, 1080
BUFFER_SECONDS = 0

running = True
buf = deque()  # holds (timestamp, frame)


def open_streamlink_fd(twitch_channel: str):
    session = streamlink.Streamlink()

    # These matter for steadiness on live HLS
    session.set_option("hls-live-edge", 1)          # stay near live edge
    session.set_option("stream-segment-threads", 2) # fetch segments in parallel
    session.set_option("hls-segment-attempts", 3)   # retry on hiccups
    session.set_option("hls-segment-timeout", 6)   # seconds

    streams = session.streams(f"https://twitch.tv/{twitch_channel}")
    if not streams:
        raise RuntimeError("No streams found")

    # Pick a reasonable quality for stability. 'best' can be heavy.
    stream = streams.get("best") or streams["best"]
    return stream.open()  # file-like object


def start_ffmpeg_decoder():
    cmd = [
        "ffmpeg",
        "-loglevel", "error",

        # IMPORTANT: streamlink HLS bytes are typically MPEG-TS
        "-f", "mpegts",
        "-i", "pipe:0",

        # low-latency-ish knobs (safe ones)
        "-fflags", "nobuffer",
        "-flags", "low_delay",

        # scale & output raw frames
        "-vf", f"scale={W}:{H}",
        "-pix_fmt", "bgr24",
        "-f", "rawvideo",
        "pipe:1",
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)



def pump_stream_to_ffmpeg(stream_fd, ffmpeg_proc):
    """Continuously feed Streamlink bytes into ffmpeg stdin."""
    global running
    try:
        while running:
            chunk = stream_fd.read(64 * 1024)
            if not chunk:
                # streamlink may block or return empty on reconnect; small sleep prevents spin
                time.sleep(0.01)
                continue
            ffmpeg_proc.stdin.write(chunk)
    except BrokenPipeError:
        pass
    except Exception:
        # If anything goes wrong, just stop; caller can restart the whole pipeline if desired
        running = False


def read_exact(pipe, nbytes) -> bytes:
    """Read exactly nbytes or return b'' if EOF."""
    data = bytearray()
    while len(data) < nbytes and running:
        chunk = pipe.read(nbytes - len(data))
        if not chunk:
            return b""
        data.extend(chunk)
    return bytes(data)


def decoder_loop(ffmpeg_proc):
    """Read decoded frames from ffmpeg stdout and push into time-based buffer."""
    global running, buf
    frame_bytes = W * H * 3

    while running:
        raw = read_exact(ffmpeg_proc.stdout, frame_bytes)
        if not raw:
            time.sleep(0.01)
            continue

        frame = np.frombuffer(raw, np.uint8).reshape((H, W, 3))
        ts = time.time()
        buf.append((ts, frame))

        # Trim to BUFFER_SECONDS of history (time-based, not FPS-based)
        cutoff = ts - BUFFER_SECONDS
        while buf and buf[0][0] < cutoff:
            buf.popleft()


def display_loop():
    """Wait for prebuffer, then display smoothly from the buffered frames."""
    global running, buf

    last_t = time.time()
    count = 0

    # Prebuffer so you don't start on an empty buffer
    while running:
        if buf and (buf[-1][0] - buf[0][0]) >= (BUFFER_SECONDS * 0.8):
            break
        time.sleep(0.01)

    last_frame = None

    while running:
        if buf:
            _, frame = buf.popleft()
            last_frame = frame
        else:
            # If we temporarily underrun, hold the last frame instead of freezing black
            frame = last_frame

        if frame is not None:
            cv2.imshow("Buffered normalized 1920x1080", frame)

        count += 1
        now = time.time()
        if now - last_t >= 1.0:
            print("Displayed FPS:", count)
            count = 0
            last_t = now

        # ESC to quit
        if cv2.waitKey(1) & 0xFF == 27:
            running = False
            break


def main():
    global running
    channel = "lcs"  # change me

    stream_fd = open_streamlink_fd(channel)
    ff = start_ffmpeg_decoder()

    t_feed = threading.Thread(target=pump_stream_to_ffmpeg, args=(stream_fd, ff), daemon=True)
    t_dec  = threading.Thread(target=decoder_loop, args=(ff,), daemon=True)
    t_disp = threading.Thread(target=display_loop, daemon=True)

    t_feed.start()
    t_dec.start()
    t_disp.start()

    try:
        while running:
            time.sleep(0.25)
    finally:
        running = False
        try:
            ff.terminate()
        except Exception:
            pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
