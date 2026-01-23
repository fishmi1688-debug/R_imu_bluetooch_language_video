import os
import queue
import threading
import time
from datetime import datetime

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SEG_MODEL_PATH = "model/best/best_simplified.onnx"

try:
    import cv2
    import numpy as np
    import onnxruntime as ort
    _IMPORT_ERROR = None
except Exception as exc:
    cv2 = None
    np = None
    ort = None
    _IMPORT_ERROR = exc

ADE20K_CLASSES = [
    "wall", "building", "sky", "floor", "tree", "ceiling", "road", "bed", "windowpane", "grass",
    "cabinet", "sidewalk", "person", "earth", "door", "table", "mountain", "plant", "curtain", "chair",
    "car", "water", "painting", "sofa", "shelf", "house", "sea", "mirror", "rug", "field",
    "armchair", "seat", "fence", "desk", "rock", "wardrobe", "lamp", "bathtub", "railing", "cushion",
    "base", "box", "column", "signboard", "chest of drawers", "counter", "sand", "sink", "skyscraper",
    "fireplace", "refrigerator", "grandstand", "path", "stairs", "runway", "case", "pool table",
    "pillow", "screen door", "staircase", "river", "bridge", "bookcase", "blind", "coffee table",
    "toilet", "flower", "book", "hill", "bench", "countertop", "stove", "palm", "kitchen island",
    "computer", "swivel chair", "boat", "bar", "arcade machine", "hovel", "bus", "towel", "light",
    "truck", "tower", "chandelier", "awning", "streetlight", "booth", "television receiver",
    "airplane", "dirt track", "apparel", "pole", "land", "bannister", "escalator", "ottoman",
    "bottle", "buffet", "poster", "stage", "van", "ship", "fountain", "conveyer belt", "canopy",
    "washer", "plaything", "swimming pool", "stool", "barrel", "basket", "waterfall", "tent", "bag",
    "minibike", "cradle", "oven", "ball", "food", "step", "tank", "trade name", "microwave", "pot",
    "animal", "bicycle", "lake", "dishwasher", "screen", "blanket", "sculpture", "hood", "sconce",
    "vase", "traffic light", "tray", "ashcan", "fan", "pier", "crt screen", "plate", "monitor",
    "bulletin board", "shower", "radiator", "glass", "clock",
]


def generate_ade20k_palette():
    np.random.seed(42)
    palette = []
    for _ in range(150):
        palette.append([
            int(np.random.randint(50, 256)),
            int(np.random.randint(50, 256)),
            int(np.random.randint(50, 256)),
        ])
    return np.array(palette, dtype=np.uint8)


def resolve_default_seg_model_path():
    candidates = [
        os.path.join(ROOT_DIR, SEG_MODEL_PATH),
        os.path.join(os.getcwd(), SEG_MODEL_PATH),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return candidates[0]


def derive_seg_output_dir(image_dir):
    if image_dir:
        base = os.path.basename(image_dir)
        parent = os.path.dirname(image_dir)
        if base.startswith("bt_images_"):
            base = base.replace("bt_images_", "bt_seg_", 1)
        else:
            base = f"{base}_seg"
        return os.path.join(parent, base)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join("imu_data", f"bt_seg_{timestamp}")


def create_image_segmenter(
    model_path=None,
    output_dir=None,
    save_outputs=True,
    **kwargs,
):
    resolved_model = model_path or resolve_default_seg_model_path()
    return ImageSegmenter(
        model_path=resolved_model,
        output_dir=output_dir,
        save_overlay=save_outputs,
        save_mask=save_outputs,
        **kwargs,
    )


def start_image_segmenter(
    model_path=None,
    output_dir=None,
    save_outputs=True,
    **kwargs,
):
    segmenter = create_image_segmenter(
        model_path=model_path,
        output_dir=output_dir,
        save_outputs=save_outputs,
        **kwargs,
    )
    if not segmenter.start():
        return None
    return segmenter


class ImageSegmenter:
    def __init__(
        self,
        model_path,
        output_dir=None,
        input_size=(512, 512),
        num_classes=150,
        max_queue=10,
        log_every=10,
        save_overlay=True,
        save_mask=True,
    ):
        self.model_path = model_path
        self.output_dir = output_dir
        self.input_size = input_size
        self.num_classes = num_classes
        self.max_queue = max_queue
        self.log_every = log_every
        self.save_overlay = save_overlay
        self.save_mask = save_mask
        self.palette = None
        self.session = None
        self.input_name = None
        self.output_name = None
        self.queue = queue.Queue(maxsize=max_queue)
        self.running = False
        self.worker = None
        self.processed = 0

    def set_output_dir(self, output_dir):
        self.output_dir = output_dir
        if self.output_dir:
            os.makedirs(self.output_dir, exist_ok=True)

    def start(self):
        if self.running:
            return True
        if _IMPORT_ERROR is not None or cv2 is None or np is None or ort is None:
            print(f"Image segmenter unavailable: {_IMPORT_ERROR}")
            return False
        if not self.model_path or not os.path.isfile(self.model_path):
            print(f"Segmentation model not found: {self.model_path}")
            return False
        if self.output_dir:
            os.makedirs(self.output_dir, exist_ok=True)
        self.palette = generate_ade20k_palette()
        available_providers = ort.get_available_providers()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" not in available_providers:
            providers = ["CPUExecutionProvider"]
        try:
            self.session = ort.InferenceSession(
                self.model_path,
                providers=providers,
            )
        except Exception as exc:
            if "CUDAExecutionProvider" in providers:
                print(f"CUDA provider unavailable, falling back to CPU: {exc}")
                try:
                    self.session = ort.InferenceSession(
                        self.model_path,
                        providers=["CPUExecutionProvider"],
                    )
                except Exception as cpu_exc:
                    print(f"Failed to initialize CPU session: {cpu_exc}")
                    return False
            else:
                print(f"Failed to initialize segmentation session: {exc}")
                return False
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.running = True
        self.worker = threading.Thread(target=self._run, name="ImageSegmenter", daemon=True)
        self.worker.start()
        providers = self.session.get_providers()
        print(f"Segmentation ready ({', '.join(providers)})")
        return True

    def stop(self):
        if not self.running:
            return
        self.running = False
        self.worker = None
        self.session = None

    def enqueue(self, image_bytes, frame_id=None, timestamp=None):
        if not self.running:
            return
        try:
            self.queue.put_nowait((image_bytes, frame_id, timestamp))
        except queue.Full:
            pass

    def _run(self):
        while self.running:
            try:
                image_bytes, frame_id, timestamp = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            self._process(image_bytes, frame_id, timestamp)

    def _process(self, image_bytes, frame_id, timestamp):
        if image_bytes is None:
            return
        image = self._decode_image(image_bytes)
        if image is None:
            return
        input_tensor, original_bgr = self._preprocess(image)
        output = self.session.run([self.output_name], {self.input_name: input_tensor})[0]
        pred_mask = self._postprocess(output, original_bgr.shape[:2])
        self.processed += 1
        if self.output_dir and (self.save_overlay or self.save_mask):
            self._save_outputs(original_bgr, pred_mask, frame_id)
        if self.log_every and self.processed % self.log_every == 0:
            top_class = self._top_class(pred_mask)
            name = ADE20K_CLASSES[top_class] if top_class < len(ADE20K_CLASSES) else str(top_class)
            prefix = f"frame {frame_id}" if frame_id is not None else "frame"
            print(f"Segmentation {prefix}: top={name}")
        _ = timestamp

    def _decode_image(self, image_bytes):
        array = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            return None
        return image

    def _preprocess(self, image_bgr):
        original_bgr = image_bgr
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(image_rgb, (self.input_size[1], self.input_size[0]))
        normalized = resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normalized = (normalized - mean) / std
        transposed = np.transpose(normalized, (2, 0, 1))
        input_tensor = np.expand_dims(transposed, axis=0).astype(np.float32)
        return input_tensor, original_bgr

    def _postprocess(self, output, original_size):
        if len(output.shape) == 4 and output.shape[1] == self.num_classes:
            pred_mask = np.argmax(output[0], axis=0)
        elif len(output.shape) == 4 and output.shape[-1] == self.num_classes:
            pred_mask = np.argmax(output[0], axis=-1)
        else:
            return np.zeros((original_size[0], original_size[1]), dtype=np.uint8)
        resized = cv2.resize(
            pred_mask.astype(np.uint8),
            (original_size[1], original_size[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        return resized

    def _save_outputs(self, original_bgr, pred_mask, frame_id):
        if not self.output_dir:
            return
        if frame_id is None:
            name = f"frame_{int(time.time() * 1000)}"
        else:
            name = f"frame_{frame_id:06d}"
        if self.save_mask:
            colored = self.palette[pred_mask][:, :, ::-1]
            mask_path = os.path.join(self.output_dir, f"{name}_mask.png")
            cv2.imwrite(mask_path, colored)
        if self.save_overlay:
            colored = self.palette[pred_mask][:, :, ::-1]
            overlay = cv2.addWeighted(original_bgr, 0.6, colored, 0.4, 0)
            overlay_path = os.path.join(self.output_dir, f"{name}_overlay.png")
            cv2.imwrite(overlay_path, overlay)

    def _top_class(self, pred_mask):
        values, counts = np.unique(pred_mask, return_counts=True)
        if values.size == 0:
            return -1
        return int(values[np.argmax(counts)])
