"""
Real-time webcam inference for XM-ViT with palm-distance gating.

Pipeline:
    Webcam frame
        -> MediaPipe hand detection
        -> Palm scale / distance estimation
        -> Distance and ROI-quality validation
        -> Palm ROI extraction
        -> Evaluation transform
        -> XM-ViT prediction
        -> Gender, age, age-group and ethnicity display

Calibration:
    1. Place the palm at a known distance, for example 30 cm.
    2. Run:
           python3 inference/webcam.py --calibration-mode --calibration-distance 30
    3. Note the displayed palm width in pixels.
    4. Run normal inference using:
           python3 inference/webcam.py \
               --calibration-distance 30 \
               --calibration-width-px YOUR_MEASURED_VALUE
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F


# -------------------------------------------------------------------------
# Project imports
# -------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.augmentations import get_eval_transforms
from models.xmvit import XMViT
from train import resolve_device
from utils.config import load_config


# -------------------------------------------------------------------------
# Label mappings
# These mappings must match the mappings used during training.
# -------------------------------------------------------------------------

GENDER_LABELS = {
    0: "Female",
    1: "Male",
}

AGE_GROUP_LABELS = {
    0: "0-17",
    1: "18-25",
    2: "26-35",
    3: "36-45",
    4: "46-55",
    5: "56+",
}

ETHNICITY_LABELS = {
    0: "Asian",
    1: "Black",
    2: "Hispanic",
    3: "Middle Eastern",
    4: "White",
    5: "Others",
}


# -------------------------------------------------------------------------
# Default operating thresholds
# -------------------------------------------------------------------------

DEFAULT_MIN_DISTANCE_CM = 25.0
DEFAULT_MAX_DISTANCE_CM = 40.0

DEFAULT_MIN_PALM_WIDTH_RATIO = 0.15
DEFAULT_MAX_PALM_WIDTH_RATIO = 0.34

DEFAULT_IDEAL_MIN_RATIO = 0.18
DEFAULT_IDEAL_MAX_RATIO = 0.30

DEFAULT_MIN_SHARPNESS = 70.0
DEFAULT_MIN_MODEL_CONFIDENCE = 0.30

# A placeholder calibration. Replace calibration_width_px after measuring.
DEFAULT_CALIBRATION_DISTANCE_CM = 30.0
DEFAULT_CALIBRATION_WIDTH_PX = 125.0


# -------------------------------------------------------------------------
# Model output helpers
# -------------------------------------------------------------------------

def get_output_tensor(
    outputs: Any,
    possible_keys: tuple[str, ...],
) -> torch.Tensor:
    """Retrieve one output tensor while supporting multiple key names."""

    if not isinstance(outputs, dict):
        raise TypeError(
            "XMViT must return a dictionary for multi-task inference. "
            f"Received: {type(outputs)}"
        )

    for key in possible_keys:
        if key in outputs:
            return outputs[key]

    raise KeyError(
        f"Could not find any of these output keys: {possible_keys}. "
        f"Available keys: {list(outputs.keys())}"
    )


def decode_predictions(
    outputs: Dict[str, torch.Tensor],
) -> Dict[str, Any]:
    """Convert raw model outputs into readable predictions."""

    gender_logits = get_output_tensor(
        outputs,
        ("gender", "gender_logits", "gender_output"),
    )

    age_output = get_output_tensor(
        outputs,
        ("age", "age_regression", "age_output"),
    )

    age_group_logits = get_output_tensor(
        outputs,
        ("age_group", "age_group_logits", "age_group_output"),
    )

    ethnicity_logits = get_output_tensor(
        outputs,
        ("ethnicity", "ethnicity_logits", "ethnicity_output"),
    )

    gender_probabilities = F.softmax(gender_logits, dim=1)
    age_group_probabilities = F.softmax(age_group_logits, dim=1)
    ethnicity_probabilities = F.softmax(ethnicity_logits, dim=1)

    gender_index = int(gender_probabilities.argmax(dim=1).item())
    age_group_index = int(age_group_probabilities.argmax(dim=1).item())
    ethnicity_index = int(ethnicity_probabilities.argmax(dim=1).item())

    predicted_age = float(age_output.reshape(-1)[0].item())

    return {
        "gender": GENDER_LABELS.get(
            gender_index,
            f"Class {gender_index}",
        ),
        "gender_confidence": float(
            gender_probabilities[0, gender_index].item()
        ),
        "age": predicted_age,
        "age_group": AGE_GROUP_LABELS.get(
            age_group_index,
            f"Class {age_group_index}",
        ),
        "age_group_confidence": float(
            age_group_probabilities[0, age_group_index].item()
        ),
        "ethnicity": ETHNICITY_LABELS.get(
            ethnicity_index,
            f"Class {ethnicity_index}",
        ),
        "ethnicity_confidence": float(
            ethnicity_probabilities[0, ethnicity_index].item()
        ),
    }


# -------------------------------------------------------------------------
# Palm geometry and distance estimation
# -------------------------------------------------------------------------

def calculate_palm_scale(
    frame: np.ndarray,
    hand_landmarks: Any,
) -> Dict[str, float]:
    """
    Calculate palm width using MediaPipe landmarks 5 and 17.

    Landmark 5:
        Index-finger MCP joint.

    Landmark 17:
        Little-finger MCP joint.
    """

    frame_height, frame_width = frame.shape[:2]

    index_mcp = hand_landmarks.landmark[5]
    pinky_mcp = hand_landmarks.landmark[17]

    x1 = float(index_mcp.x * frame_width)
    y1 = float(index_mcp.y * frame_height)

    x2 = float(pinky_mcp.x * frame_width)
    y2 = float(pinky_mcp.y * frame_height)

    palm_width_pixels = float(
        np.hypot(
            x2 - x1,
            y2 - y1,
        )
    )

    palm_width_ratio = (
        palm_width_pixels / float(frame_width)
        if frame_width > 0
        else 0.0
    )

    return {
        "palm_width_pixels": palm_width_pixels,
        "palm_width_ratio": palm_width_ratio,
    }


def estimate_distance_cm(
    palm_width_pixels: float,
    calibration_distance_cm: float,
    calibration_width_px: float,
) -> Optional[float]:
    """
    Estimate webcam-to-palm distance using inverse apparent size.

    distance = calibration_constant / current_palm_width_pixels

    calibration_constant =
        calibration_distance_cm * calibration_width_px
    """

    if palm_width_pixels <= 0:
        return None

    if calibration_distance_cm <= 0 or calibration_width_px <= 0:
        return None

    calibration_constant = (
        calibration_distance_cm
        * calibration_width_px
    )

    return calibration_constant / palm_width_pixels


def smooth_value(
    history: Deque[float],
    new_value: float,
) -> float:
    """Append a measurement and return its median for stable display."""

    history.append(float(new_value))
    return float(np.median(np.asarray(history, dtype=np.float32)))


# -------------------------------------------------------------------------
# ROI extraction and quality
# -------------------------------------------------------------------------

def extract_hand_roi(
    frame: np.ndarray,
    hand_landmarks: Any,
    padding_ratio: float = 0.20,
) -> Optional[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
    """
    Extract a padded square hand ROI from MediaPipe landmarks.

    Returns:
        roi
        bounding box as x1, y1, x2, y2
    """

    height, width = frame.shape[:2]

    x_coordinates = [
        int(landmark.x * width)
        for landmark in hand_landmarks.landmark
    ]

    y_coordinates = [
        int(landmark.y * height)
        for landmark in hand_landmarks.landmark
    ]

    x_min = max(min(x_coordinates), 0)
    y_min = max(min(y_coordinates), 0)
    x_max = min(max(x_coordinates), width - 1)
    y_max = min(max(y_coordinates), height - 1)

    box_width = x_max - x_min
    box_height = y_max - y_min

    if box_width <= 0 or box_height <= 0:
        return None

    padding = int(
        max(box_width, box_height)
        * padding_ratio
    )

    center_x = (x_min + x_max) // 2
    center_y = (y_min + y_max) // 2

    square_size = (
        max(box_width, box_height)
        + (2 * padding)
    )

    half_size = square_size // 2

    x1 = max(center_x - half_size, 0)
    y1 = max(center_y - half_size, 0)
    x2 = min(center_x + half_size, width)
    y2 = min(center_y + half_size, height)

    roi = frame[y1:y2, x1:x2]

    if roi.size == 0:
        return None

    return roi, (x1, y1, x2, y2)


def calculate_sharpness(
    roi_bgr: np.ndarray,
) -> float:
    """Calculate image sharpness using Laplacian variance."""

    if roi_bgr.size == 0:
        return 0.0

    gray = cv2.cvtColor(
        roi_bgr,
        cv2.COLOR_BGR2GRAY,
    )

    return float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F,
        ).var()
    )


def prepare_tensor(
    roi_bgr: np.ndarray,
    transform: Any,
    device: torch.device,
) -> torch.Tensor:
    """Convert OpenCV BGR ROI into a model-ready tensor."""

    roi_rgb = cv2.cvtColor(
        roi_bgr,
        cv2.COLOR_BGR2RGB,
    )

    transformed = transform(
        image=roi_rgb,
    )

    image_tensor = transformed["image"]

    if not isinstance(image_tensor, torch.Tensor):
        image_tensor = torch.from_numpy(
            image_tensor
        ).permute(
            2,
            0,
            1,
        ).float()

    return image_tensor.unsqueeze(0).to(device)


# -------------------------------------------------------------------------
# Validation and display
# -------------------------------------------------------------------------

def prediction_confidence_is_valid(
    prediction: Dict[str, Any],
    minimum_confidence: float,
) -> bool:
    """Require every classification task to pass the confidence gate."""

    return all(
        float(prediction[key]) >= minimum_confidence
        for key in (
            "gender_confidence",
            "age_group_confidence",
            "ethnicity_confidence",
        )
    )


def get_range_status(
    distance_cm: Optional[float],
    palm_width_ratio: float,
    minimum_distance_cm: float,
    maximum_distance_cm: float,
    minimum_ratio: float,
    maximum_ratio: float,
    ideal_minimum_ratio: float,
    ideal_maximum_ratio: float,
) -> Tuple[bool, str, Tuple[int, int, int]]:
    """
    Validate both physical-distance estimate and normalized palm scale.

    Returns:
        range_valid
        status_text
        BGR status colour
    """

    if palm_width_ratio < minimum_ratio:
        return (
            False,
            "TOO FAR - MOVE PALM CLOSER",
            (0, 0, 255),
        )

    if palm_width_ratio > maximum_ratio:
        return (
            False,
            "TOO CLOSE - MOVE PALM AWAY",
            (0, 0, 255),
        )

    if distance_cm is not None:
        if distance_cm > maximum_distance_cm:
            return (
                False,
                "TOO FAR - MOVE PALM CLOSER",
                (0, 0, 255),
            )

        if distance_cm < minimum_distance_cm:
            return (
                False,
                "TOO CLOSE - MOVE PALM AWAY",
                (0, 0, 255),
            )

    if ideal_minimum_ratio <= palm_width_ratio <= ideal_maximum_ratio:
        return (
            True,
            "IDEAL CAPTURE RANGE",
            (0, 255, 0),
        )

    return (
        True,
        "ACCEPTABLE CAPTURE RANGE",
        (0, 255, 255),
    )


def draw_transparent_panel(
    frame: np.ndarray,
    top_left: Tuple[int, int],
    bottom_right: Tuple[int, int],
    opacity: float = 0.62,
) -> None:
    """Draw a transparent black information panel."""

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        top_left,
        bottom_right,
        (0, 0, 0),
        thickness=-1,
    )

    cv2.addWeighted(
        overlay,
        opacity,
        frame,
        1.0 - opacity,
        0,
        frame,
    )


def draw_prediction_panel(
    frame: np.ndarray,
    prediction: Optional[Dict[str, Any]],
    message: str = "Waiting for prediction...",
) -> None:
    """Always draw label headings and show prediction values when available."""

    draw_transparent_panel(
        frame,
        (10, 10),
        (590, 205),
    )

    if prediction is None:
        lines = [
            "Gender: Waiting...",
            "Predicted age: Waiting...",
            "Age group: Waiting...",
            "Ethnicity: Waiting...",
            message,
        ]
    else:
        lines = [
            (
                f"Gender: {prediction['gender']} "
                f"({prediction['gender_confidence'] * 100:.1f}%)"
            ),
            f"Predicted age: {prediction['age']:.1f}",
            (
                f"Age group: {prediction['age_group']} "
                f"({prediction['age_group_confidence'] * 100:.1f}%)"
            ),
            (
                f"Ethnicity: {prediction['ethnicity']} "
                f"({prediction['ethnicity_confidence'] * 100:.1f}%)"
            ),
            message,
        ]

    for index, text in enumerate(lines):
        colour = (0, 255, 255) if index == 4 else (255, 255, 255)
        cv2.putText(
            frame,
            text,
            (25, 42 + index * 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            colour,
            2,
            cv2.LINE_AA,
        )

def draw_measurement_panel(
    frame: np.ndarray,
    distance_cm: Optional[float],
    palm_width_pixels: float,
    palm_width_ratio: float,
    sharpness: float,
    status_text: str,
    status_colour: Tuple[int, int, int],
) -> None:
    """Draw range, distance and image-quality measurements."""

    frame_height, frame_width = frame.shape[:2]

    panel_width = min(520, frame_width - 20)
    panel_top = max(frame_height - 155, 10)

    draw_transparent_panel(
        frame,
        (10, panel_top),
        (panel_width, frame_height - 10),
    )

    distance_text = (
        f"{distance_cm:.1f} cm"
        if distance_cm is not None
        else "Unavailable"
    )

    lines = [
        f"Estimated distance: {distance_text}",
        (
            f"Palm width: {palm_width_pixels:.1f} px | "
            f"Scale ratio: {palm_width_ratio:.3f}"
        ),
        f"ROI sharpness: {sharpness:.1f}",
        status_text,
    ]

    for index, text in enumerate(lines):
        colour = (
            status_colour
            if index == len(lines) - 1
            else (255, 255, 255)
        )

        cv2.putText(
            frame,
            text,
            (22, panel_top + 30 + index * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            colour,
            2,
            cv2.LINE_AA,
        )


# -------------------------------------------------------------------------
# Model loading
# -------------------------------------------------------------------------

def load_model(
    checkpoint_path: str,
) -> tuple[
    XMViT,
    torch.device,
    Dict[str, Any],
]:
    """Load configuration, model and trained checkpoint."""

    config = load_config()

    device = resolve_device(
        config["device"]
    )

    model_config = config["model"]

    model = XMViT(
        **model_config
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model_state = (
        checkpoint["model"]
        if isinstance(checkpoint, dict) and "model" in checkpoint
        else checkpoint
    )

    model.load_state_dict(
        model_state
    )

    model.eval()

    print(f"Loaded checkpoint: {checkpoint_path}")

    if isinstance(checkpoint, dict):
        print(
            f"Checkpoint epoch: "
            f"{checkpoint.get('epoch', 'unknown')}"
        )

    return model, device, config


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Real-time XM-ViT palm inference with calibrated "
            "webcam-to-palm distance gating."
        )
    )

    parser.add_argument(
        "--checkpoint",
        default="outputs/checkpoints/best.pt",
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.60,
        help="Minimum MediaPipe detection confidence.",
    )

    parser.add_argument(
        "--predict-every",
        type=int,
        default=5,
        help="Run model prediction every N frames.",
    )

    parser.add_argument(
        "--calibration-mode",
        action="store_true",
        help=(
            "Display palm width for calibration and disable "
            "XM-ViT prediction."
        ),
    )

    parser.add_argument(
        "--calibration-distance",
        type=float,
        default=DEFAULT_CALIBRATION_DISTANCE_CM,
        help="Known calibration distance in centimetres.",
    )

    parser.add_argument(
        "--calibration-width-px",
        type=float,
        default=DEFAULT_CALIBRATION_WIDTH_PX,
        help=(
            "Measured palm width in pixels at the known "
            "calibration distance."
        ),
    )

    parser.add_argument(
        "--min-distance",
        type=float,
        default=DEFAULT_MIN_DISTANCE_CM,
        help="Minimum accepted webcam-to-palm distance in cm.",
    )

    parser.add_argument(
        "--max-distance",
        type=float,
        default=DEFAULT_MAX_DISTANCE_CM,
        help="Maximum accepted webcam-to-palm distance in cm.",
    )

    parser.add_argument(
        "--min-palm-ratio",
        type=float,
        default=DEFAULT_MIN_PALM_WIDTH_RATIO,
        help="Minimum palm-width/frame-width ratio.",
    )

    parser.add_argument(
        "--max-palm-ratio",
        type=float,
        default=DEFAULT_MAX_PALM_WIDTH_RATIO,
        help="Maximum palm-width/frame-width ratio.",
    )

    parser.add_argument(
        "--ideal-min-ratio",
        type=float,
        default=DEFAULT_IDEAL_MIN_RATIO,
    )

    parser.add_argument(
        "--ideal-max-ratio",
        type=float,
        default=DEFAULT_IDEAL_MAX_RATIO,
    )

    parser.add_argument(
        "--min-sharpness",
        type=float,
        default=DEFAULT_MIN_SHARPNESS,
        help="Minimum accepted Laplacian sharpness.",
    )

    parser.add_argument(
        "--model-confidence",
        type=float,
        default=DEFAULT_MIN_MODEL_CONFIDENCE,
        help=(
            "Minimum accepted confidence for gender, "
            "age-group and ethnicity."
        ),
    )

    parser.add_argument(
        "--smoothing-window",
        type=int,
        default=7,
        help="Median smoothing window for distance measurements.",
    )

    args = parser.parse_args()

    if args.predict_every <= 0:
        raise ValueError("--predict-every must be greater than zero.")

    if args.smoothing_window <= 0:
        raise ValueError("--smoothing-window must be greater than zero.")

    if args.min_distance >= args.max_distance:
        raise ValueError(
            "--min-distance must be smaller than --max-distance."
        )

    if args.min_palm_ratio >= args.max_palm_ratio:
        raise ValueError(
            "--min-palm-ratio must be smaller than --max-palm-ratio."
        )

    if args.calibration_mode:
        model = None
        device = None
        config = load_config()
    else:
        model, device, config = load_model(
            args.checkpoint
        )

    image_size = config["data"]["image_size"]

    transform = get_eval_transforms(
        image_size
    )

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=args.confidence,
        min_tracking_confidence=0.55,
    )

    camera = cv2.VideoCapture(
        args.camera
    )

    if not camera.isOpened():
        hands.close()
        raise RuntimeError(
            f"Could not open webcam index {args.camera}."
        )

    # Request a stable webcam resolution where supported.
    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        1280,
    )
    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        720,
    )

    frame_number = 0

    latest_prediction: Optional[
        Dict[str, Any]
    ] = None
    prediction_message = "Waiting for valid palm ROI..."

    distance_history: Deque[float] = deque(
        maxlen=args.smoothing_window
    )

    palm_width_history: Deque[float] = deque(
        maxlen=args.smoothing_window
    )

    print("Webcam started.")
    print("Show one open palm clearly to the camera.")
    print(
        f"Accepted distance: "
        f"{args.min_distance:.1f}-{args.max_distance:.1f} cm"
    )
    print(
        f"Calibration: "
        f"{args.calibration_distance:.1f} cm at "
        f"{args.calibration_width_px:.1f} px"
    )

    if args.calibration_mode:
        print("Calibration mode enabled.")
        print(
            "Hold the palm at the known calibration distance "
            "and note the displayed median palm width."
        )

    print("Press Q or ESC to exit.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Failed to read webcam frame.")
                break

            frame = cv2.flip(
                frame,
                1,
            )

            frame_rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB,
            )

            detection = hands.process(
                frame_rgb
            )

            if detection.multi_hand_landmarks:
                hand_landmarks = (
                    detection.multi_hand_landmarks[0]
                )

                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                )

                palm_scale = calculate_palm_scale(
                    frame,
                    hand_landmarks,
                )

                current_palm_width_px = palm_scale[
                    "palm_width_pixels"
                ]

                palm_width_ratio = palm_scale[
                    "palm_width_ratio"
                ]

                smoothed_palm_width_px = smooth_value(
                    palm_width_history,
                    current_palm_width_px,
                )

                current_distance_cm = estimate_distance_cm(
                    smoothed_palm_width_px,
                    args.calibration_distance,
                    args.calibration_width_px,
                )

                smoothed_distance_cm: Optional[float]

                if current_distance_cm is not None:
                    smoothed_distance_cm = smooth_value(
                        distance_history,
                        current_distance_cm,
                    )
                else:
                    smoothed_distance_cm = None

                extracted = extract_hand_roi(
                    frame,
                    hand_landmarks,
                )

                if extracted is not None:
                    roi, bounding_box = extracted
                    x1, y1, x2, y2 = bounding_box

                    sharpness = calculate_sharpness(
                        roi
                    )

                    range_valid, status_text, status_colour = (
                        get_range_status(
                            distance_cm=smoothed_distance_cm,
                            palm_width_ratio=palm_width_ratio,
                            minimum_distance_cm=args.min_distance,
                            maximum_distance_cm=args.max_distance,
                            minimum_ratio=args.min_palm_ratio,
                            maximum_ratio=args.max_palm_ratio,
                            ideal_minimum_ratio=args.ideal_min_ratio,
                            ideal_maximum_ratio=args.ideal_max_ratio,
                        )
                    )

                    quality_valid = (
                        sharpness >= args.min_sharpness
                    )

                    if not quality_valid:
                        status_text = (
                            "IMAGE BLURRY - HOLD PALM STILL"
                        )
                        status_colour = (0, 0, 255)

                    # Run inference whenever a valid hand ROI exists.
                    # Distance and sharpness remain quality warnings rather
                    # than hard blockers, so labels do not disappear.
                    prediction_allowed = not args.calibration_mode

                    box_colour = (
                        (0, 255, 0)
                        if prediction_allowed
                        else (0, 0, 255)
                    )

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        box_colour,
                        2,
                    )

                    if args.calibration_mode:
                        latest_prediction = None
                        prediction_message = "Calibration mode: prediction disabled"
                        status_text = (
                            "CALIBRATION MODE - HOLD AT "
                            f"{args.calibration_distance:.1f} CM"
                        )
                        status_colour = (255, 255, 0)

                    elif prediction_allowed:
                        if frame_number % args.predict_every == 0:
                            assert model is not None
                            assert device is not None

                            input_tensor = prepare_tensor(
                                roi,
                                transform,
                                device,
                            )

                            try:
                                with torch.inference_mode():
                                    outputs = model(input_tensor)

                                candidate_prediction = decode_predictions(outputs)
                                latest_prediction = candidate_prediction
                                prediction_message = "Live XM-ViT prediction"

                                if not prediction_confidence_is_valid(
                                    candidate_prediction,
                                    args.model_confidence,
                                ):
                                    prediction_message = "Low confidence in one or more labels"
                                    status_text = (
                                        "PREDICTION SHOWN - SOME TASKS "
                                        "HAVE LOW CONFIDENCE"
                                    )
                                    status_colour = (0, 165, 255)
                            except Exception as inference_error:
                                latest_prediction = None
                                prediction_message = (
                                    "Inference error: "
                                    + str(inference_error)[:55]
                                )
                                print(f"Inference error: {inference_error}")

                    else:
                        prediction_message = "Waiting for palm ROI..."

                    draw_prediction_panel(
                        frame,
                        latest_prediction,
                        prediction_message,
                    )

                    draw_measurement_panel(
                        frame=frame,
                        distance_cm=smoothed_distance_cm,
                        palm_width_pixels=smoothed_palm_width_px,
                        palm_width_ratio=palm_width_ratio,
                        sharpness=sharpness,
                        status_text=status_text,
                        status_colour=status_colour,
                    )

            else:
                latest_prediction = None
                prediction_message = "No hand detected"
                distance_history.clear()
                palm_width_history.clear()

                draw_prediction_panel(
                    frame,
                    latest_prediction,
                    prediction_message,
                )

                cv2.putText(
                    frame,
                    "Show one open palm to the camera",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.putText(
                frame,
                "Q / ESC: Exit",
                (20, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(
                "XM-ViT Real-Time Palm Analysis",
                frame,
            )

            frame_number += 1

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

    finally:
        camera.release()
        hands.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()