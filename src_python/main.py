#!/usr/bin/env python3
"""
Moving-object detection with the 4-stage pipeline from Tu et al. (2015),
"A Biologically Inspired Vision-Based Approach for Detecting Multiple
Moving Objects in Complex Outdoor Scenes":

  1. Horn-Schunck dense optical flow (on half-resolution frames)
  2. FastICA separation of foreground / background flow
  3. 3x3 sliding-window PCA on foreground flow -> major eigenvalue map (lambda1)
  4. Thresholding + morphological closing/filling + Canny edge fusion
     -> contours -> bounding boxes

Usage:
    python main.py                        # webcam 0
    python main.py path/to/video.mp4      # video file
    python main.py video.mp4 --output out.mp4 --no-display
"""

import argparse
import os
import sys
import time
import warnings
from contextlib import nullcontext

# Limit CPU threads before importing NumPy / OpenCV / scikit-learn so that
# OpenBLAS / OpenMP / MKL pick up the setting during initialization.
_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _preset_thread_env(argv=None) -> None:
    """Pre-scan argv for --threads and export thread-limit env vars."""
    argv = sys.argv[1:] if argv is None else list(argv)
    threads = None
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--threads" and i + 1 < len(argv):
            try:
                threads = int(argv[i + 1])
            except ValueError:
                threads = None
            i += 2
            continue
        if arg.startswith("--threads="):
            try:
                threads = int(arg.split("=", 1)[1])
            except ValueError:
                threads = None
        i += 1
    if threads is not None and threads > 0:
        for var in _THREAD_ENV_VARS:
            os.environ[var] = str(threads)


_preset_thread_env()

import cv2
import numpy as np
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover - threadpoolctl is a sklearn dependency
    threadpool_limits = None


# ---------------------------------------------------------------------------
# Stage 1: Horn-Schunck dense optical flow
# ---------------------------------------------------------------------------
def horn_schunck(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    alpha: float = 1.0,
    n_iter: int = 25,
):
    """Horn-Schunck dense optical flow (paper Eq. 4-5)."""
    prev_f = prev_gray.astype(np.float32) / 255.0
    curr_f = curr_gray.astype(np.float32) / 255.0

    # Image derivatives Ix, Iy, It
    kernel_x = np.array([[-1, 1], [-1, 1]], dtype=np.float32) * 0.25
    kernel_y = np.array([[-1, -1], [1, 1]], dtype=np.float32) * 0.25
    kernel_t = np.ones((2, 2), dtype=np.float32) * 0.25

    fx = cv2.filter2D(prev_f, -1, kernel_x) + cv2.filter2D(curr_f, -1, kernel_x)
    fy = cv2.filter2D(prev_f, -1, kernel_y) + cv2.filter2D(curr_f, -1, kernel_y)
    ft = cv2.filter2D(curr_f, -1, kernel_t) - cv2.filter2D(prev_f, -1, kernel_t)

    u = np.zeros_like(prev_f, dtype=np.float32)
    v = np.zeros_like(prev_f, dtype=np.float32)

    avg_kernel = np.array(
        [
            [1 / 12, 1 / 6, 1 / 12],
            [1 / 6, 0.0, 1 / 6],
            [1 / 12, 1 / 6, 1 / 12],
        ],
        dtype=np.float32,
    )

    denom = alpha**2 + fx**2 + fy**2 + 1e-6

    for _ in range(n_iter):
        u_avg = cv2.filter2D(u, -1, avg_kernel)
        v_avg = cv2.filter2D(v, -1, avg_kernel)
        term = (fx * u_avg + fy * v_avg + ft) / denom
        u = u_avg - fx * term
        v = v_avg - fy * term

    return u, v


# ---------------------------------------------------------------------------
# Stage 2: FastICA foreground / background separation
# ---------------------------------------------------------------------------
def separate_foreground_ica(flow_prev: tuple, flow_curr: tuple):
    """
    Apply FastICA to two consecutive optical flow fields to separate the
    foreground and background flow components (paper Sec. 2.2).

    Each pixel is an observation [u_prev, v_prev, u_curr, v_curr].  The two
    unmixed independent components are converted back to (u, v) fields
    aligned with the current flow direction; the component with the stronger
    sparse motion energy (95th percentile magnitude) is kept as foreground.
    """
    u1, v1 = flow_prev
    u2, v2 = flow_curr
    h, w = u1.shape

    # Stack [u1, v1, u2, v2] across all pixels -> shape: (N, 4)
    X = np.stack(
        [u1.ravel(), v1.ravel(), u2.ravel(), v2.ravel()], axis=1
    ).astype(np.float64)

    # Degenerate zero-motion guard
    if float(np.std(X)) < 1e-5:
        return u2, v2

    n_comp = min(2, X.shape[1])
    # Unit direction of the current flow, shared by all candidates
    mag_curr = np.hypot(u2, v2) + 1e-6
    nx = u2 / mag_curr
    ny = v2 / mag_curr

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        try:
            ica = FastICA(
                n_components=n_comp,
                max_iter=200,
                tol=1e-3,
                random_state=42,
                whiten="unit-variance",
            )
            S = ica.fit_transform(X)  # (N, 2)
        except Exception:
            return u2, v2

    if not np.all(np.isfinite(S)):
        return u2, v2

    # Choose the component with higher local motion energy as foreground
    best_u, best_v = u2, v2
    best_score = -1.0

    for idx in range(n_comp):
        comp_map = S[:, idx].reshape(h, w).astype(np.float32)
        cand_u = comp_map * nx
        cand_v = comp_map * ny
        score = float(np.percentile(np.hypot(cand_u, cand_v), 95))
        if score > best_score:
            best_score = score
            best_u, best_v = cand_u, cand_v

    return best_u.astype(np.float32), best_v.astype(np.float32)


# ---------------------------------------------------------------------------
# Stage 3: 3x3 sliding-window PCA -> major eigenvalue (lambda1) map
# ---------------------------------------------------------------------------
def pca_major_eigenvalue_map(u_fg: np.ndarray, v_fg: np.ndarray) -> np.ndarray:
    """
    Slide a 3x3 window over (U_foreground, V_foreground), build the centered
    9x2 sample matrix, compute its 2x2 covariance and keep the largest
    eigenvalue lambda1 at the window center (paper Sec. 2.3, Fig. 8).
    Fully vectorized with stride tricks.
    """
    h, w = u_fg.shape
    pad_u = np.pad(u_fg, 1, mode="edge")
    pad_v = np.pad(v_fg, 1, mode="edge")

    # Sliding 3x3 windows -> shape: (h, w, 3, 3)
    win_u = np.lib.stride_tricks.sliding_window_view(pad_u, (3, 3))
    win_v = np.lib.stride_tricks.sliding_window_view(pad_v, (3, 3))

    # Each 3x3 window becomes 9 samples of 2 features [u, v] -> (h, w, 9, 2)
    pts = np.stack(
        [win_u.reshape(h, w, 9), win_v.reshape(h, w, 9)], axis=-1
    ).astype(np.float32)
    centered = pts - pts.mean(axis=2, keepdims=True)

    # Covariance entries (unnormalized sum form Sigma = X_bar^T X_bar)
    s_xx = np.sum(centered[..., 0] ** 2, axis=-1)
    s_yy = np.sum(centered[..., 1] ** 2, axis=-1)
    s_xy = np.sum(centered[..., 0] * centered[..., 1], axis=-1)

    # Largest eigenvalue of 2x2 symmetric matrix [[s_xx, s_xy], [s_xy, s_yy]]
    trace = s_xx + s_yy
    diff = s_xx - s_yy
    lambda1 = 0.5 * (trace + np.sqrt(np.maximum(0.0, diff**2 + 4.0 * s_xy**2)))

    # Normalize to [0, 255]
    max_val = float(np.percentile(lambda1, 99.5))
    if max_val > 1e-8:
        norm_map = np.clip((lambda1 / max_val) * 255.0, 0, 255).astype(np.uint8)
    else:
        norm_map = np.zeros((h, w), dtype=np.uint8)

    return norm_map


# ---------------------------------------------------------------------------
# Stage 4: Thresholding + morphology + Canny fusion -> bounding boxes
# ---------------------------------------------------------------------------
def detect_moving_boxes(
    frame_bgr: np.ndarray,
    flow_prev: tuple,
    flow_curr: tuple,
    thresh_val: int = 65,
    min_area: int = 250,
    small_bgr: np.ndarray | None = None,
):
    """Threshold lambda1 + morphology + Canny edge fusion -> bounding boxes."""
    h_small, w_small = flow_curr[0].shape
    if small_bgr is None:
        small_bgr = cv2.resize(
            frame_bgr, (w_small, h_small), interpolation=cv2.INTER_AREA
        )
    gray_small = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)

    u_fg, v_fg = separate_foreground_ica(flow_prev, flow_curr)
    lam1_map = pca_major_eigenvalue_map(u_fg, v_fg)

    _, motion_mask = cv2.threshold(lam1_map, thresh_val, 255, cv2.THRESH_BINARY)

    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_CLOSE, kernel_close)
    dilated_motion = cv2.dilate(closed_mask, kernel_dilate, iterations=1)

    # Combine motion areas with spatial Canny edges (paper Sec. 2.3, Fig. 10)
    edges = cv2.Canny(gray_small, 50, 150)
    combined = cv2.bitwise_or(
        closed_mask, cv2.bitwise_and(edges, dilated_motion)
    )
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_close)

    contours, _ = cv2.findContours(
        combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    orig_h, orig_w = frame_bgr.shape[:2]
    scale_x = orig_w / float(w_small)
    scale_y = orig_h / float(h_small)

    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        boxes.append(
            (
                int(x * scale_x),
                int(y * scale_y),
                int(w * scale_x),
                int(h * scale_y),
            )
        )

    return boxes, lam1_map, combined


# ---------------------------------------------------------------------------
# Main loop / CLI
# ---------------------------------------------------------------------------
def parse_source(value: str):
    """Return an int camera index for numeric strings, else the file path."""
    try:
        return int(value)
    except ValueError:
        return value


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid int value: {value!r}")
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer (>= 1)")
    return number


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect moving objects with the Tu et al. (2015) pipeline."
    )
    parser.add_argument(
        "source",
        nargs="?",
        default="0",
        help="Camera index (e.g. 0) or path to a video file (default: 0)",
    )
    parser.add_argument(
        "-o", "--output", default=None,
        help="Optional path to write the annotated video (e.g. out.mp4)",
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="Do not open OpenCV preview windows (headless mode)",
    )
    parser.add_argument(
        "--scale", type=float, default=0.5,
        help="Resize factor for flow computation (default: 0.5, as in paper)",
    )
    parser.add_argument(
        "--alpha", type=float, default=1.5,
        help="Horn-Schunck smoothness weight (default: 1.5)",
    )
    parser.add_argument(
        "--iters", type=int, default=20,
        help="Horn-Schunck iterations (default: 20)",
    )
    parser.add_argument(
        "--threshold", type=int, default=65,
        help="Threshold on normalized lambda1 map, 0-255 (default: 65)",
    )
    parser.add_argument(
        "--min-area", type=int, default=250,
        help="Minimum contour area in small-image pixels (default: 250)",
    )
    parser.add_argument(
        "--max-frames", type=int, default=0,
        help="Stop after N frames (0 = process all)",
    )
    parser.add_argument(
        "--threads", type=positive_int, default=None,
        metavar="N",
        help=(
            "Limit CPU threads used by OpenCV / NumPy / BLAS / FastICA to N "
            "(default: no limit, use all available CPUs)"
        ),
    )
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    source = parse_source(args.source)

    if not (0.0 < args.scale <= 1.0):
        raise ValueError("--scale must be in (0, 1]")

    # Apply CPU thread limit to OpenCV and the numerical libraries.
    if args.threads is not None:
        os.environ.update({var: str(args.threads) for var in _THREAD_ENV_VARS})
        try:
            cv2.setNumThreads(args.threads)
        except Exception:
            pass

    thread_ctx = (
        threadpool_limits(limits=args.threads)
        if args.threads is not None and threadpool_limits is not None
        else nullcontext()
    )

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {args.source}")

    # Preview windows only make sense when a display is available
    show_windows = not args.no_display
    if show_windows and sys.platform.startswith("linux"):
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            show_windows = False
            print("No display detected; running in headless mode.", file=sys.stderr)

    fps_in = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps_in) or fps_in <= 0:
        fps_in = 25.0

    writer = None
    writer_failed = False

    prev_gray_small = None
    prev_flow = None
    frame_count = 0
    start_time = time.perf_counter()

    try:
        with thread_ctx:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                h, w = frame.shape[:2]

                # Halve width and height as done in Sec. 3 of the paper
                w_small = max(1, int(round(w * args.scale)))
                h_small = max(1, int(round(h * args.scale)))
                small_bgr = cv2.resize(
                    frame, (w_small, h_small), interpolation=cv2.INTER_AREA
                )
                gray_small = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)

                vis = frame.copy()
                boxes = []

                if prev_gray_small is not None:
                    curr_flow = horn_schunck(
                        prev_gray_small, gray_small,
                        alpha=args.alpha, n_iter=args.iters,
                    )
                    if prev_flow is not None:
                        boxes, lam1_map, mask = detect_moving_boxes(
                            frame, prev_flow, curr_flow,
                            thresh_val=args.threshold,
                            min_area=args.min_area,
                            small_bgr=small_bgr,
                        )
                        for (x, y, bw, bh) in boxes:
                            cv2.rectangle(
                                vis, (x, y), (x + bw, y + bh), (0, 255, 0), 2
                            )
                            cv2.putText(
                                vis, "Moving", (x, max(20, y - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
                            )

                        if show_windows:
                            cv2.imshow("lambda1_map", lam1_map)
                            cv2.imshow("combined_mask", mask)

                    prev_flow = curr_flow

                prev_gray_small = gray_small

                if args.output and not writer_failed:
                    if writer is None:
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(args.output, fourcc, fps_in, (w, h))
                        if not writer.isOpened():
                            writer_failed = True
                            print(
                                f"Warning: cannot open output video '{args.output}'",
                                file=sys.stderr,
                            )
                    if not writer_failed:
                        writer.write(vis)

                if show_windows:
                    try:
                        cv2.imshow("Tu2015_BiologicallyInspired_Motion", vis)
                        key = cv2.waitKey(1) & 0xFF
                    except cv2.error:
                        show_windows = False
                        print(
                            "GUI unavailable; continuing without preview windows.",
                            file=sys.stderr,
                        )
                        key = 255
                    if key == ord("q") or key == 27:
                        break

                if args.max_frames and frame_count >= args.max_frames:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show_windows:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    elapsed = max(time.perf_counter() - start_time, 1e-9)
    print(
        f"Processed {frame_count} frame(s) in {elapsed:.2f}s "
        f"({frame_count / elapsed:.1f} FPS)."
    )
    if args.output and writer is not None and not writer_failed:
        print(f"Annotated video saved to: {args.output}")


if __name__ == "__main__":
    main()
