# %%
import gdown
import cv2
from pathlib import Path
import supervision as sv
from IPython.display import Video
import numpy as np
from inference import get_model
from trackers import DeepSORTFeatureExtractor, DeepSORTTracker

# %%
ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
ROBOFLOW_API_KEY = (ROOT_DIR / "roboflow_api_key.txt").read_text().strip()
HF_TOKEN = (ROOT_DIR / "hf_token.txt").read_text().strip()

# %%
MODEL_ID = "basketball-player-detection-3-ycjdo/4"
MODEL_ID = "basketball-w2xcw/1"
model = get_model(model_id=MODEL_ID, api_key=ROBOFLOW_API_KEY)

feature_extractor = DeepSORTFeatureExtractor.from_timm(model_name="mobilenetv4_conv_small.e1200_r224_in1k")
tracker = DeepSORTTracker(feature_extractor=feature_extractor)

# %%
GDRIVE_URL = "https://drive.google.com/drive/folders/1oC2a25MvlqA2QjwcVU32qEf4ilQRT10j"
video_paths = gdown.download_folder(url=GDRIVE_URL, output=str(DATA_DIR))
video_paths = [
    DATA_DIR / "0.mp4",
    DATA_DIR / "1.mp4",
    DATA_DIR / "2.mp4",
    DATA_DIR / "3.mp4",
    DATA_DIR / "brit.mp4",
]

# %%
brit_trimmed_path = video_paths[4].with_suffix(".trimmed.mp4")
!ffmpeg -y -loglevel error -i {video_paths[4]} -ss 00:00:00 -to 00:01:00 -c copy {brit_trimmed_path}
video_paths[4] = brit_trimmed_path

# %%
vid_id = 3
video_path = Path(video_paths[vid_id])
Video(video_path, width=640)

# %%
from scoreboard import find_scoreboard

scoreboard = find_scoreboard(video_path, sample_frames=100, std_threshold=10, visualise=True)
scoreboard = [int(x) for x in scoreboard]

# %%
CLASS_IDS = {
    0: "ball",
    1: "unknown",  # ball-in-basket?
    2: "unknown",  # number?
    3: "player",
    4: "player-in-possession",
    5: "player-jump-shot",
    6: "player-layup-dunk",
    7: "player-shot-block",
    8: "referee",
    9: "rim",
}

CONFIDENCE = 0.3
IOU_THRESHOLD = 0.9
NMS_THRESHOLD = 0.3

COLOR = sv.ColorPalette.from_hex([
    "#ffff00", "#ff9b00", "#ff66ff", "#3399ff", "#ff66b2", "#ff8080",
    "#b266ff", "#9999ff", "#66ffff", "#33ff99", "#66ff66", "#99ff00",
])


# %%
box_annotator = sv.BoxAnnotator(color=COLOR)
label_annotator = sv.LabelAnnotator(color=COLOR, text_color=sv.Color.BLACK)

def callback(frame: np.ndarray, index: int) -> np.ndarray:
    result = model.infer(frame, confidence=CONFIDENCE, iou_threshold=IOU_THRESHOLD)[0]
    detections = sv.Detections.from_inference(result)

    annotated_frame = frame.copy()
    annotated_frame = box_annotator.annotate(
        scene=annotated_frame,
        detections=detections)
    annotated_frame = label_annotator.annotate(
        scene=annotated_frame,
        detections=detections)
    return annotated_frame

detected_video_path = video_path.with_suffix(".detected.mp4")
sv.process_video(
    source_path=video_path,
    target_path=detected_video_path,
    callback=callback,
    show_progress=True
)

compressed_video_path = detected_video_path.with_name(detected_video_path.stem + ".compressed.mp4")
!ffmpeg -y -loglevel error -i {detected_video_path} -vcodec libx264 -crf 28 {compressed_video_path}

# %%
Video(compressed_video_path, width=640)

# %%
color = sv.ColorPalette.from_hex([
    "#ffff00", "#ff9b00", "#ff8080", "#ff66b2", "#ff66ff", "#b266ff",
    "#9999ff", "#3399ff", "#66ffff", "#33ff99", "#66ff66", "#99ff00"
])

box_annotator = sv.BoxAnnotator(
    color=color,
    color_lookup=sv.ColorLookup.TRACK)

trace_annotator = sv.TraceAnnotator(
    color=color,
    color_lookup=sv.ColorLookup.TRACK,
    thickness=2,
    trace_length=100)

label_annotator = sv.LabelAnnotator(
    color=color,
    color_lookup=sv.ColorLookup.TRACK,
    text_color=sv.Color.BLACK,
    text_scale=0.8)

frame_samples = []

def callback(frame, i):
    result = model.infer(frame, confidence=CONFIDENCE)[0]
    detections = sv.Detections.from_inference(result).with_nms(threshold=NMS_THRESHOLD)
    # detections = detections[detections.class_id == 0]  # 0 = ball
    detections = tracker.update(detections, frame=frame)

    annotated_image = frame.copy()
    annotated_image = box_annotator.annotate(annotated_image, detections)
    annotated_image = trace_annotator.annotate(annotated_image, detections)
    annotated_image = label_annotator.annotate(annotated_image, detections, detections.tracker_id)

    if i % 30 == 0 and i != 0:
        frame_samples.append(annotated_image)

    return annotated_image

tracker.reset()

traced_video_path = video_path.with_suffix(".traced.mp4")
sv.process_video(
    source_path=video_path,
    target_path=traced_video_path,
    callback=callback,
    show_progress=True,
)

compressed_traced_video_path = traced_video_path.with_name(traced_video_path.stem + ".compressed.mp4")
!ffmpeg -y -loglevel error -i {traced_video_path} -vcodec libx264 -crf 28 {compressed_traced_video_path}

# %%
Video(compressed_traced_video_path, width=640)

# %%
orb = cv2.ORB_create(nfeatures=2000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

camera_trajectory = np.zeros((600, 600, 3), dtype=np.uint8)
arrow_scale = 5  # 50.0
trajectory_scale = 0.05  # 5.0

R_total = np.eye(3)
t_total = np.zeros((3, 1))
zooms = []

prev_frame = None

def callback(frame, i):
    global prev_frame, R_total, t_total, zoom

    # Draw a mask over the scoreboard
    x, y, w, h = scoreboard
    frame[y:y+h, x:x+w] = 0

    if prev_frame is None:
        prev_frame = frame
        return frame

    kp1, des1 = orb.detectAndCompute(prev_frame, None)
    kp2, des2 = orb.detectAndCompute(frame, None)
    matches = bf.match(des1, des2)

    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    # Get zoom factor using keypoint distances
    if len(src_pts) < 2 or len(dst_pts) < 2:
        pass
    else:
        dists_src = np.linalg.norm(src_pts - np.mean(src_pts, axis=0), axis=2)
        dists_dst = np.linalg.norm(dst_pts - np.mean(dst_pts, axis=0), axis=0)
        zoom = np.median(dists_dst) / np.median(dists_src) if np.median(dists_src) != 0 else 1.0
    zooms.append(zoom)

    # Estimate essential matrix and recover pose
    E, mask = cv2.findEssentialMat(dst_pts, src_pts, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    if E is None:
        R = np.eye(3)
        t = np.zeros((3, 1))
    else:
        _, R, t, mask = cv2.recoverPose(E, dst_pts, src_pts)

    t *= zoom
    R_total = R @ R_total
    t_total += R_total @ t

    x, y = int(t_total[0] * trajectory_scale) + camera_trajectory.shape[1] // 2, int(t_total[2] * trajectory_scale) + camera_trajectory.shape[0] // 2
    # color cycles with frame index i
    h = int((i * 5) % 180)  # hue 0-179 in OpenCV
    hsv = np.uint8([[[h, 200, 255]]])  # (H, S, V)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    c = (int(bgr[0]), int(bgr[1]), int(bgr[2]))
    cv2.circle(camera_trajectory, (x, y), 1, c, 2)

    prev_frame = frame.copy()

    # Visualise matched keypoints
    for m in matches:
        pt1 = tuple(map(int, kp1[m.queryIdx].pt))
        pt2 = tuple(map(int, kp2[m.trainIdx].pt))
        cv2.circle(frame, pt2, 3, (0, 255, 0), -1)
        cv2.line(frame, pt1, pt2, (255, 0, 0), 1)

    # Visualise motion vector on frame
    center = (frame.shape[1] // 2, frame.shape[0] // 2)
    motion_vec = (int(t[0] * arrow_scale), int(t[2] * arrow_scale))
    arrow_end = (center[0] + motion_vec[0], center[1] + motion_vec[1])
    cv2.arrowedLine(frame, center, arrow_end, (0, 0, 255), 2, tipLength=0.3)

    # Visualise trajectory on frame
    traj_small = cv2.resize(camera_trajectory, (200, 200))
    h, w, _ = traj_small.shape
    frame[0:h, 0:w] = traj_small

    # Visualise zoom as text
    cv2.putText(frame, f"Zoom: {zoom:.2f}", (50, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return frame


trajectory_video_path = video_path.with_suffix(".trajectory.mp4")
sv.process_video(
    source_path=video_path,
    target_path=trajectory_video_path,
    callback=callback,
    show_progress=True,
)

compressed_trajectory_video_path = trajectory_video_path.with_name(trajectory_video_path.stem + ".compressed.mp4")
!ffmpeg -y -loglevel error -i {trajectory_video_path} -vcodec libx264 -crf 28 {compressed_trajectory_video_path}

# %%
Video(compressed_trajectory_video_path, width=640)

# %%
import matplotlib.pyplot as plt

# convert BGR (OpenCV) to RGB for correct colors in matplotlib
traj_rgb = cv2.cvtColor(camera_trajectory, cv2.COLOR_BGR2RGB)

fig, (ax_img, ax_plot) = plt.subplots(
    1, 2, figsize=(14, 6), gridspec_kw={'width_ratios': [2, 1]}
)

ax_img.imshow(traj_rgb)
ax_img.axis("off")
ax_img.set_title("Camera Trajectory")

ax_plot.plot(np.arange(len(zooms)), zooms, color="tab:blue", label="Zoom Factor")
ax_plot.set_xlabel("Frame Index")
ax_plot.set_ylabel("Zoom Factor")
ax_plot.set_title("Camera Zoom Over Time")
ax_plot.grid(True)
ax_plot.legend()

plt.tight_layout()
plt.show()

# %%

