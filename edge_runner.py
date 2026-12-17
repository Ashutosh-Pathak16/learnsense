import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import cv2

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if os.path.join(PROJECT_ROOT, "cv_pipeline") not in sys.path:
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "cv_pipeline"))

from cv_pipeline.feature_extractor import VisionPipeline
from ml_engine.predictor import AttentionPredictor


def parse_source(raw_source: str) -> Any:
    cleaned = raw_source.strip()
    if cleaned.isdigit():
        return int(cleaned)
    return cleaned


def open_capture(source: Any) -> cv2.VideoCapture:
    if isinstance(source, int):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened() and os.name == "nt":
            cap.release()
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video/camera source: {source}")
    return cap


def request_json(
    method: str,
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    api_key: str = "",
    timeout: float = 10.0,
) -> Dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-Train-Key"] = api_key

    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def score_faces(
    faces: List[Dict[str, Any]],
    predictor: AttentionPredictor,
    yaw_offset: float = 0.0,
    pitch_offset: float = 0.0,
) -> Tuple[int, int, int, int, float]:
    attentive = 0
    distracted = 0
    sleeping = 0

    for face in faces:
        features = dict(face)
        if yaw_offset != 0.0 and "yaw" in features:
            features["yaw"] = float(features["yaw"]) - yaw_offset
            if "abs_yaw_mean_5s" in features:
                features["abs_yaw_mean_5s"] = abs(float(features["yaw"]))
        if pitch_offset != 0.0 and "pitch" in features:
            features["pitch"] = float(features["pitch"]) - pitch_offset

        label = predictor.predict_label(features)
        if label == 2:
            sleeping += 1
        elif label == 1:
            distracted += 1
        else:
            attentive += 1

    total = len(faces)
    if total == 0:
        score = 0.0
    else:
        # Attentive = 1.0, Distracted = 0.4, Sleeping = 0.0
        weighted = (attentive * 1.0) + (distracted * 0.4)
        score = round((weighted / total) * 100.0, 2)

    return total, attentive, distracted, sleeping, score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LearnSense Local / Edge Ingestion Runner (Webcam, Video, or RTSP)"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera index (e.g. 0), video file path, or RTSP/HTTP stream URL",
    )
    parser.add_argument(
        "--subject",
        type=str,
        default="Period 1 - Edge Feed",
        help="Session / period title when starting a new session",
    )
    parser.add_argument(
        "--session-id",
        type=int,
        default=0,
        help="Existing session ID to log into (0 starts a new session automatically)",
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default="https://learnsense-api.onrender.com",
        help="FastAPI backend base URL",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("LEARNSENSE_API_KEY", os.environ.get("TRAIN_ACCESS_KEY", "")),
        help="Access key sent in X-Train-Key header",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=3.5,
        help="Seconds between metric posts to the backend",
    )
    parser.add_argument(
        "--max-faces",
        type=int,
        default=15,
        help="Maximum faces tracked per frame by VisionPipeline",
    )
    parser.add_argument(
        "--yaw-offset",
        type=float,
        default=0.0,
        help="Optional baseline yaw offset (degrees) for angled/CCTV cameras",
    )
    parser.add_argument(
        "--pitch-offset",
        type=float,
        default=0.0,
        help="Optional baseline pitch offset (degrees) for angled/CCTV cameras",
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="Flip frame horizontally (useful for front webcams)",
    )
    parser.add_argument(
        "--show-preview",
        action="store_true",
        help="Show local OpenCV preview window (press 'q' to stop)",
    )
    parser.add_argument(
        "--no-api",
        action="store_true",
        help="Run local CV + ML without sending metrics to the backend",
    )
    parser.add_argument(
        "--keep-session",
        action="store_true",
        help="Do not end the session on exit",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = parse_source(args.source)
    api_base = args.api_url.rstrip("/")
    api_key = args.api_key.strip()

    pipeline = VisionPipeline(max_num_faces=args.max_faces)
    predictor = AttentionPredictor()
    cap = open_capture(source)

    session_id: Optional[int] = args.session_id if args.session_id > 0 else None
    created_session = False

    if not args.no_api and session_id is None:
        try:
            resp = request_json(
                "POST",
                f"{api_base}/api/sessions/start",
                payload={"subject_name": args.subject},
                api_key=api_key,
            )
            session_id = int(resp.get("session_id") or resp.get("id"))
            created_session = True
            print(f"[Edge] Started session #{session_id} ('{args.subject}')")
        except urllib.error.URLError as exc:
            print(f"[Edge Warn] Could not start session ({exc}). Continuing locally.")

    last_post_time = 0.0
    print(f"[Edge] Reading source '{args.source}' -> posting every {args.interval}s. Press Ctrl+C to stop.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                # If reading a recorded file, loop or stop cleanly; if stream, retry briefly
                if isinstance(source, str) and not source.lower().startswith(("rtsp://", "http://", "https://")) and os.path.exists(source):
                    break
                time.sleep(0.25)
                continue

            if args.mirror:
                frame = cv2.flip(frame, 1)

            now = time.time()
            _, faces = pipeline.extract_features(frame, timestamp=now)
            total, att, dis, slp, score = score_faces(
                faces,
                predictor,
                yaw_offset=args.yaw_offset,
                pitch_offset=args.pitch_offset,
            )

            if args.show_preview:
                overlay = f"Faces:{total} Att:{att} Dis:{dis} Slp:{slp} Score:{score:.1f}%"
                cv2.putText(frame, overlay, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                cv2.imshow("LearnSense Edge Runner", frame)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

            if (now - last_post_time) >= args.interval:
                last_post_time = now
                if args.no_api or session_id is None:
                    print(f"[Local] Faces={total} Att={att} Dis={dis} Slp={slp} Score={score:.1f}%")
                else:
                    payload = {
                        "session_id": session_id,
                        "total_faces": total,
                        "attentive_count": att,
                        "distracted_count": dis,
                        "sleeping_count": slp,
                        "avg_attention_score": score,
                    }
                    try:
                        request_json(
                            "POST",
                            f"{api_base}/api/metrics/log",
                            payload=payload,
                            api_key=api_key,
                        )
                        print(f"[Edge -> API] Session #{session_id} | Faces={total} Att={att} Dis={dis} Slp={slp} Score={score:.1f}%")
                    except urllib.error.HTTPError as exc:
                        body = exc.read().decode("utf-8", errors="ignore")
                        print(f"[Edge Error] HTTP {exc.code}: {body}")
                    except urllib.error.URLError as exc:
                        print(f"[Edge Warn] Post failed ({exc}). Retrying next interval.")

    except KeyboardInterrupt:
        print("\n[Edge] Stopping runner...")
    finally:
        cap.release()
        if args.show_preview:
            cv2.destroyAllWindows()
        pipeline.close()

        if not args.no_api and created_session and session_id is not None and not args.keep_session:
            try:
                request_json(
                    "POST",
                    f"{api_base}/api/sessions/{session_id}/end",
                    payload={},
                    api_key=api_key,
                )
                print(f"[Edge] Ended session #{session_id}")
            except Exception as exc:
                print(f"[Edge Warn] Could not end session #{session_id}: {exc}")


if __name__ == "__main__":
    main()