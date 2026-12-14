"""Offline OpenMMLab YOLOX person detection and RTMPose COCO-17 inference."""
import hashlib
import os
from pathlib import Path


MODELS = {
    "yolox-m.onnx": "3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23",
    "rtmpose-m.onnx": "5c0a4bf67953e6d2ac43ce15e77dc9d5d354ae18430a47d2c5963a7bc5683e3c",
}
EXTRACTED = {
    "yolox-m.onnx": "20230928/yolox_onnx/yolox_m_8xb8-300e_humanart-c2c7a14a/end2end.onnx",
    "rtmpose-m.onnx": "20230831/rtmpose_onnx/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504/end2end.onnx",
}
JOINTS = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
          "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
          "left_knee", "right_knee", "left_ankle", "right_ankle")
DETECTION_THRESHOLD = .30
JOINT_THRESHOLD = .42
MAX_PEOPLE = 12


class MotionUnavailable(RuntimeError):
    pass


def model_bytes(directory, name):
    path = Path(directory) / name
    if not path.is_file():
        path = Path(directory) / EXTRACTED[name]
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise MotionUnavailable(f"无法读取本地模型 {name}，请核对 FILM_WORKER_MOTION_MODELS") from exc
    if hashlib.sha256(data).hexdigest() != MODELS[name]:
        raise MotionUnavailable(f"本地模型 {name} 的 SHA-256 不匹配，已停止加载")
    return data


def unknown(score=0.):
    return dict(x=None, y=None, confidence=0., raw_confidence=round(float(score), 4), source="unknown")


class PoseEngine:
    def __init__(self, directory):
        directory = directory or os.environ.get("FILM_WORKER_MOTION_MODELS")
        if not directory:
            raise MotionUnavailable("未指定本地模型目录 FILM_WORKER_MOTION_MODELS")
        try:
            import cv2
            import numpy as np
            import onnxruntime as ort
        except (ImportError, OSError) as exc:
            raise MotionUnavailable(f"缺少动作推理运行库，请检查 requirements-motion.txt ({exc})") from exc
        self.versions = dict(numpy=np.__version__, opencv=cv2.__version__, onnxruntime=ort.__version__)
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")

        def session(name):
            data = model_bytes(directory, name)
            try:
                return ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])
            except Exception as exc:
                raise MotionUnavailable(f"模型 {name} 初始化失败 ({exc})") from exc

        self.detector = session("yolox-m.onnx")
        self.pose = session("rtmpose-m.onnx")
        self.mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        self.std = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    def detect(self, image):
        import cv2
        import numpy as np

        height, width = image.shape[:2]
        ratio = 640 / max(height, width)
        w, h = max(1, round(width * ratio)), max(1, round(height * ratio))
        padded = np.full((640, 640, 3), 114, dtype=np.uint8)
        padded[:h, :w] = cv2.resize(image, (w, h))
        data = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
        # This export has NMS in the graph. It expects unnormalized BGR input.
        detections, labels = self.detector.run(["dets", "labels"], {"input": data})
        candidates = []
        for det, label in zip(detections[0], labels[0]):
            if label != 0 or det[4] < DETECTION_THRESHOLD or not np.isfinite(det).all():
                continue
            box = np.clip(det[:4] / ratio, 0, [width, height, width, height]).round(2).tolist()
            if min(box[2] - box[0], box[3] - box[1]) >= 10:
                candidates.append((round(float(det[4]), 4), box))
        candidates.sort(reverse=True)
        if not candidates:
            return [], 0

        # Reproduce the RTMPose export's 1.25x top-down crop and RGB normalization.
        crops, transforms = [], []
        for score, (x1, y1, x2, y2) in candidates[:MAX_PEOPLE]:
            scale = 1.25 * max((x2 - x1) / 192, (y2 - y1) / 256)
            x, y = (x1 + x2) / 2 - 96 * scale, (y1 + y2) / 2 - 128 * scale
            matrix = np.array([[scale, 0, x], [0, scale, y]], dtype=np.float32)
            crop = cv2.warpAffine(image, matrix, (192, 256), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            crops.append((crop[:, :, ::-1] - self.mean) / self.std)
            transforms.append((x, y, scale))
        batch = np.ascontiguousarray(np.stack(crops).transpose(0, 3, 1, 2))
        sx, sy = self.pose.run(["simcc_x", "simcc_y"], {"input": batch})
        scores = np.minimum(sx.max(-1), sy.max(-1)).clip(0, 1)
        xs, ys = sx.argmax(-1) / 2, sy.argmax(-1) / 2
        people = []
        for i, (x, y, scale) in enumerate(transforms):
            joints = {}
            for j, name in enumerate(JOINTS):
                u, v = x + scale * xs[i, j], y + scale * ys[i, j]
                confidence = float(scores[i, j])
                if not np.isfinite(confidence):
                    raise MotionUnavailable("姿态模型返回了无效分数")
                if confidence >= JOINT_THRESHOLD and 0 <= u < width and 0 <= v < height:
                    joints[name] = dict(x=round(float(u), 2), y=round(float(v), 2),
                                        confidence=round(confidence, 4), source="pose")
                else:
                    joints[name] = unknown(confidence)
            if sum(joints[k]["source"] == "pose" for k in JOINTS[5:]) >= 3:
                score, box = candidates[i]
                people.append(dict(box=box, detection_confidence=score, joints=joints))
        return people, max(0, len(candidates) - MAX_PEOPLE)
