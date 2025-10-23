from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pytesseract
from PIL import Image
from tqdm.auto import tqdm


def find_scoreboard(
    video_path: str,
    sample_frames: int = 20,
    std_threshold: float = 10.0,
    visualise: bool = True,
) -> tuple:
    """Find the scoreboard region in an NBA video by identifying low std areas.

    Args:
        video_path: Path to the video file
        sample_frames: Number of frames to sample for std calculation
        std_threshold: Threshold for std of scoreboard pixels
        visualise: If True, plot a std histogram and heatmap

    Returns:
        tuple: (x, y, w, h) coordinates of scoreboard rectangle
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Sample random frames across entire video
    frame_indices = np.random.choice(total_frames, size=sample_frames, replace=False)
    frame_indices.sort()  # Sort for sequential access

    # Initialize matrix to store frames
    frames = np.zeros(
        (
            sample_frames,
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        )
    )

    # Read sampled frames
    for i, idx in enumerate(tqdm(frame_indices)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cap.release()

    # Calculate pixel-wise std across frames
    std = np.std(frames, axis=0)

    # Find bounding box around low std regions
    mask = std < std_threshold
    y_indices, x_indices = np.where(mask)
    if len(x_indices) == 0:
        raise ValueError(
            "No regions found below the std threshold. Try increasing the threshold."
        )

    x = np.min(x_indices)
    y = np.min(y_indices)
    w = np.max(x_indices) - x
    h = np.max(y_indices) - y

    if visualise:
        # Plot histogram of std values
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.hist(std.ravel(), bins=50)
        plt.axvline(
            x=std_threshold,
            color="r",
            linestyle="--",
            label=f"Threshold={std_threshold}",
        )
        plt.legend()
        plt.title("Standard Deviation Histogram")

        # Plot heatmap
        plt.subplot(1, 2, 2)
        plt.imshow(std, cmap="viridis")
        plt.colorbar()
        plt.plot([x, x + w, x + w, x, x], [y, y, y + h, y + h, y], "r-", linewidth=2)
        plt.title("Standard Deviation Heatmap")
        plt.show()

    return x, y, w, h


def draw_rectangle_on_video(input_path: str, output_path: str, rect: tuple, filled=False):
    """Draw a rectangle on every frame of a video.

    Args:
        input_path: Path to input video file
        output_path: Path to save output video
        rect: Tuple of (x, y, w, h) coordinates for rectangle
    """
    cap = cv2.VideoCapture(input_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    x, y, w, h = rect
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), -1 if filled else 2)
        out.write(frame)

    cap.release()
    out.release()


def save_cropped_frames(
    input_path: str,
    output_dir: str,
    rect: tuple,
    seconds_between: int = 1,
    prefix: str = "frame",
):
    """Save cropped frames from a video with specified seconds between frames.

    Args:
        input_path: Path to input video file
        output_dir: Directory to save frames
        rect: Tuple of (x, y, w, h) coordinates for rectangle
        seconds_between: Number of seconds between saved frames
        prefix: Prefix for frame filenames
    """
    cap = cv2.VideoCapture(input_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_between = fps * seconds_between

    x, y, w, h = rect
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    frame_count = 0

    for _ in tqdm(range(total_frames), desc="Processing frames"):
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frames_between == 0:
            cropped = frame[y : y + h, x : x + w]
            frame_path = f"{output_dir}/{prefix}_{frame_count // fps:06d}.jpg"
            cv2.imwrite(frame_path, cropped)

        frame_count += 1

    cap.release()


def ocr_image(image_path: str) -> str:
    """Apply OCR to an image file and return extracted text.

    Args:
        image_path: Path to image file

    Returns:
        str: Extracted text from image
    """
    try:
        image = Image.open(image_path)
        text = pytesseract.image_to_string(image)
        return text.strip()

    except Exception as e:
        print(f"Error performing OCR: {str(e)}")
        return ""
