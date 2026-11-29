#!/usr/bin/env python3
"""Generate a synthetic demo video and add censoring to it.

Produces:
  demo_clean.mp4   -- the original (ground truth, used for PSNR metrics)
  demo_censored.mp4-- same video with a pixel-mosaic region and a
                      Gaussian-blur region burned in (browser-friendly H.264)

The scene is deliberately structured (moving gradient, textured ball,
high-contrast text) so the reconstruction has real detail to recover.
"""
import subprocess
import numpy as np
import cv2

W, H, FPS, SEC = 960, 540, 24, 6
N = FPS * SEC

# Censor regions (fixed boxes, like typical burned-in censoring)
BOX_PX = (608, 112, 880, 320)   # pixel mosaic box
BOX_BL = (300, 150, 570, 350)   # gaussian blur box (covers sign + ball path)
GRID = 16                       # mosaic block size
SIGMA = 9.0                     # blur strength


def frame(t):
    """Synthetic scene at time t (seconds)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # moving diagonal color gradient
    phase = t * 0.8
    r = 128 + 120 * np.sin(0.011 * xx + 0.007 * yy + phase)
    g = 128 + 120 * np.sin(0.013 * xx - 0.009 * yy + phase + 2.1)
    b = 128 + 120 * np.sin(-0.008 * xx + 0.012 * yy + phase + 4.2)
    img = np.dstack([r, g, b]).astype(np.uint8)

    # a "sign" with text that sits under the blur censor box (content to
    # recover; real censors cover text/signs/faces, which are smooth)
    cv2.rectangle(img, (320, 180), (550, 250), (245, 245, 245), -1)
    cv2.rectangle(img, (320, 180), (550, 250), (60, 60, 60), 3)
    cv2.putText(img, "CONFIDENTIAL", (335, 228),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2, cv2.LINE_AA)

    # moving ball with an emoji-like pattern (hard edges + text)
    bx = int(120 + (W - 240) * (0.5 - 0.5 * np.cos(t / SEC * 2 * np.pi)))
    by = int(H * 0.42 + 40 * np.sin(t * 2.0))
    rad = 60
    cv2.circle(img, (bx, by), rad, (30, 30, 30), -1)
    cv2.circle(img, (bx, by), rad - 8, (245, 220, 90), -1)
    cv2.putText(img, "FACE", (bx - 34, by + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA)

    # caption bar (high-frequency text)
    cv2.rectangle(img, (40, 20), (640, 70), (255, 255, 255), -1)
    cv2.putText(img, "RESTORATION DEMO", (52, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
    return img


def pixelate(img, box, grid):
    x0, y0, x1, y1 = box
    x0 -= x0 % grid; y0 -= y0 % grid
    x1 -= x1 % grid; y1 -= y1 % grid
    roi = img[y0:y1, x0:x1]
    h, w = roi.shape[:2]
    small = cv2.resize(roi, (w // grid, h // grid), interpolation=cv2.INTER_AREA)
    out = img.copy()
    out[y0:y1, x0:x1] = cv2.resize(small, (w, h),
                                   interpolation=cv2.INTER_NEAREST)
    return out


def main():
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw_clean = cv2.VideoWriter("/tmp/demo_clean_raw.mp4", fourcc, FPS, (W, H))
    vw_cens = cv2.VideoWriter("/tmp/demo_censored_raw.mp4", fourcc, FPS, (W, H))
    for i in range(N):
        f = frame(i / FPS)
        vw_clean.write(f)
        c = pixelate(f, BOX_PX, GRID)
        x0, y0, x1, y1 = BOX_BL
        c[y0:y1, x0:x1] = cv2.GaussianBlur(c[y0:y1, x0:x1], (0, 0), SIGMA)
        vw_cens.write(c)
    vw_clean.release()
    vw_cens.release()

    out = "/home/z/my-project/download/mosaic-restore-studio/demo"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i",
                    "/tmp/demo_clean_raw.mp4", "-c:v", "libx264", "-pix_fmt",
                    "yuv420p", "-crf", "18", "/tmp/demo_clean.mp4"], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i",
                    "/tmp/demo_censored_raw.mp4", "-c:v", "libx264", "-pix_fmt",
                    "yuv420p", "-crf", "18", f"{out}/censored.mp4"], check=True)
    subprocess.run(["cp", "/tmp/demo_clean.mp4", f"{out}/_ground_truth.mp4"],
                   check=True)
    print("wrote censored.mp4 and _ground_truth.mp4")


if __name__ == "__main__":
    main()
