"""
Test best_simplified.onnx model - Simplified version
Direct parameter specification for inference
"""

import cv2
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import os
import time

# ADE20K 150 classes
ADE20K_CLASSES = [
    'wall', 'building', 'sky', 'floor', 'tree', 'ceiling', 'road', 'bed', 'windowpane', 'grass',
    'cabinet', 'sidewalk', 'person', 'earth', 'door', 'table', 'mountain', 'plant', 'curtain', 'chair',
    'car', 'water', 'painting', 'sofa', 'shelf', 'house', 'sea', 'mirror', 'rug', 'field',
    'armchair', 'seat', 'fence', 'desk', 'rock', 'wardrobe', 'lamp', 'bathtub', 'railing', 'cushion',
    'base', 'box', 'column', 'signboard', 'chest of drawers', 'counter', 'sand', 'sink', 'skyscraper', 'fireplace',
    'refrigerator', 'grandstand', 'path', 'stairs', 'runway', 'case', 'pool table', 'pillow', 'screen door', 'staircase',
    'river', 'bridge', 'bookcase', 'blind', 'coffee table', 'toilet', 'flower', 'book', 'hill', 'bench',
    'countertop', 'stove', 'palm', 'kitchen island', 'computer', 'swivel chair', 'boat', 'bar', 'arcade machine', 'hovel',
    'bus', 'towel', 'light', 'truck', 'tower', 'chandelier', 'awning', 'streetlight', 'booth', 'television receiver',
    'airplane', 'dirt track', 'apparel', 'pole', 'land', 'bannister', 'escalator', 'ottoman', 'bottle', 'buffet',
    'poster', 'stage', 'van', 'ship', 'fountain', 'conveyer belt', 'canopy', 'washer', 'plaything', 'swimming pool',
    'stool', 'barrel', 'basket', 'waterfall', 'tent', 'bag', 'minibike', 'cradle', 'oven', 'ball',
    'food', 'step', 'tank', 'trade name', 'microwave', 'pot', 'animal', 'bicycle', 'lake', 'dishwasher',
    'screen', 'blanket', 'sculpture', 'hood', 'sconce', 'vase', 'traffic light', 'tray', 'ashcan', 'fan',
    'pier', 'crt screen', 'plate', 'monitor', 'bulletin board', 'shower', 'radiator', 'glass', 'clock',
]


def generate_ade20k_palette():
    """Generate fixed palette for ADE20K 150 classes."""
    np.random.seed(42)
    palette = []
    for _ in range(150):
        palette.append([
            int(np.random.randint(50, 256)),
            int(np.random.randint(50, 256)),
            int(np.random.randint(50, 256)),
        ])
    return np.array(palette, dtype=np.uint8)


class BestONNXInferencer:
    """ONNX model inferencer using best_simplified.onnx."""

    def __init__(self, onnx_path, input_size=(512, 512), num_classes=150,
                 enable_profiling=False, profile_dir=None):
        self.onnx_path = onnx_path
        self.input_size = input_size
        self.num_classes = num_classes
        self.palette = generate_ade20k_palette()
        self._profiling_enabled = enable_profiling
        self._profile_dir = profile_dir

        sess_options = ort.SessionOptions()
        if enable_profiling:
            sess_options.enable_profiling = True
            if profile_dir:
                os.makedirs(profile_dir, exist_ok=True)
                sess_options.profile_file_prefix = os.path.join(profile_dir, "ort_profile")

        print(f"Loading ONNX model: {onnx_path}")
        self.session = ort.InferenceSession(
            onnx_path,
            sess_options,
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider'],
        )

        available_providers = self.session.get_providers()
        if 'CUDAExecutionProvider' in available_providers:
            print("Using GPU (CUDA) for inference")
        else:
            print("Using CPU for inference")
        print(f"Available providers: {available_providers}")

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        print(f"Input name: {self.input_name}")
        print(f"Input shape: {self.session.get_inputs()[0].shape}")
        print(f"Output name: {self.output_name}")
        print(f"Output shape: {self.session.get_outputs()[0].shape}")

    def end_profiling(self):
        """Finalize ORT profiling and return the profile path."""
        if not self._profiling_enabled:
            return None
        return self.session.end_profiling()

    def preprocess(self, image_path):
        """Image preprocessing."""
        original_image = cv2.imread(image_path)
        if original_image is None:
            raise ValueError(f"Cannot read image: {image_path}")

        original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        self.original_size = original_image.shape[:2]

        image_resized = cv2.resize(original_image, (self.input_size[1], self.input_size[0]))
        image_normalized = image_resized.astype(np.float32) / 255.0

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image_normalized = (image_normalized - mean) / std

        image_transposed = np.transpose(image_normalized, (2, 0, 1))
        input_tensor = np.expand_dims(image_transposed, axis=0).astype(np.float32)

        return input_tensor, original_image

    def postprocess(self, output):
        """Post-process output."""
        if len(output.shape) == 4 and output.shape[1] == self.num_classes:
            pred_mask = np.argmax(output[0], axis=0)
        elif len(output.shape) == 4 and output.shape[-1] == self.num_classes:
            pred_mask = np.argmax(output[0], axis=-1)
        else:
            raise ValueError(f"Unsupported output shape: {output.shape}")

        pred_mask_resized = cv2.resize(
            pred_mask.astype(np.uint8),
            (self.original_size[1], self.original_size[0]),
            interpolation=cv2.INTER_NEAREST,
        )

        return pred_mask_resized

    def predict(self, image_path):
        """Perform prediction."""
        preprocess_start = time.time()
        input_tensor, original_image = self.preprocess(image_path)
        preprocess_time = time.time() - preprocess_start

        print("Running inference...")
        inference_start = time.time()
        outputs = self.session.run([self.output_name], {self.input_name: input_tensor})
        inference_time = time.time() - inference_start
        output = outputs[0]

        postprocess_start = time.time()
        pred_mask = self.postprocess(output)
        postprocess_time = time.time() - postprocess_start

        print(f"  - Preprocessing time: {preprocess_time*1000:.2f}ms")
        print(f"  - Model inference time: {inference_time*1000:.2f}ms")
        print(f"  - Postprocessing time: {postprocess_time*1000:.2f}ms")
        print(f"  - Total inference time: {(preprocess_time + inference_time + postprocess_time)*1000:.2f}ms")

        return pred_mask, original_image

    def get_class_statistics(self, pred_mask):
        """Get class statistics."""
        unique_classes, counts = np.unique(pred_mask, return_counts=True)
        total_pixels = pred_mask.size

        stats = []
        for cls_id, count in zip(unique_classes, counts):
            if cls_id < len(ADE20K_CLASSES):
                cls_name = ADE20K_CLASSES[cls_id]
            else:
                cls_name = f"Unknown-{cls_id}"

            percentage = (count / total_pixels) * 100
            stats.append({
                'class_id': int(cls_id),
                'class_name': cls_name,
                'pixel_count': int(count),
                'percentage': round(percentage, 2),
            })

        stats = sorted(stats, key=lambda x: x['pixel_count'], reverse=True)
        return stats

    def visualize(self, image, pred_mask, save_path=None):
        """Visualize segmentation results."""
        plt.rcParams['font.family'] = 'DejaVu Sans'

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        axes[0].imshow(image)
        axes[0].set_title('Original Image', fontsize=14)
        axes[0].axis('off')

        colored_mask = self.palette[pred_mask]
        axes[1].imshow(colored_mask)
        axes[1].set_title('Segmentation Mask', fontsize=14)
        axes[1].axis('off')

        overlay = cv2.addWeighted(image, 0.6, colored_mask, 0.4, 0)
        axes[2].imshow(overlay)
        axes[2].set_title('Overlay', fontsize=14)
        axes[2].axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved: {save_path}")

        plt.close(fig)


def main():
    # Configuration parameters
    ONNX_MODEL = 'model/best/best_simplified.onnx'
    IMAGE_PATH = '1.jpg'
    OUTPUT_DIR = 'onnx_best_results/1'
    WARMUP_RUNS = 1
    RUNS = 5
    ENABLE_ORT_PROFILING = False
    PROFILE_DIR = OUTPUT_DIR
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("=" * 60)
    print("Initializing Best ONNX Inferencer...")
    print(f"Model path: {ONNX_MODEL}")
    print(f"Image path: {IMAGE_PATH}")
    print("=" * 60)
    
    try:
        # Initialize inferencer
        start_time = time.time()
        inferencer = BestONNXInferencer(
            onnx_path=ONNX_MODEL,
            input_size=(512, 512),
            num_classes=150,
            enable_profiling=ENABLE_ORT_PROFILING,
            profile_dir=PROFILE_DIR,
        )
        init_time = time.time() - start_time
        print(f"Model initialization time: {init_time:.3f}s")
        
        print("\n" + "=" * 60)
        print("Running inference...")
        print("=" * 60)
        
        # Perform inference
        run_times = []
        warmup_times = []
        pred_mask = None
        original_image = None
        for i in range(WARMUP_RUNS + RUNS):
            inference_start = time.time()
            pred_mask, original_image = inferencer.predict(IMAGE_PATH)
            inference_time = time.time() - inference_start
            if i < WARMUP_RUNS:
                warmup_times.append(inference_time)
            else:
                run_times.append(inference_time)

        avg_inference = sum(run_times) / len(run_times)
        total_inference = sum(run_times) + sum(warmup_times)
        print(f"\nAverage inference time (runs={RUNS}, warmup={WARMUP_RUNS}): {avg_inference:.3f}s")
        print(f"Prediction mask shape: {pred_mask.shape}")
        print(f"Original image shape: {original_image.shape}")
        
        # Class statistics
        print("\n" + "=" * 60)
        print("Class Statistics (Top 10):")
        print("=" * 60)
        
        stats = inferencer.get_class_statistics(pred_mask)
        for i, stat in enumerate(stats[:10], 1):
            print(f"{i:2d}. {stat['class_name']:20s} | "
                  f"Pixels: {stat['pixel_count']:8d} | "
                  f"Percentage: {stat['percentage']:5.2f}%")
        
        # Save segmentation result
        image_name = os.path.splitext(os.path.basename(IMAGE_PATH))[0]
        save_path = os.path.join(OUTPUT_DIR, f'{image_name}_segmentation.png')
        inferencer.visualize(original_image, pred_mask, save_path=save_path)
        
        # Save mask
        mask_save_path = os.path.join(OUTPUT_DIR, f'{image_name}_mask.png')
        cv2.imwrite(mask_save_path, pred_mask)
        print(f"\nSegmentation mask saved: {mask_save_path}")
        
        # Detected classes
        unique_ids = np.unique(pred_mask)
        print(f"\nDetected class IDs: {unique_ids[:10]}...")

        if ENABLE_ORT_PROFILING:
            profile_path = inferencer.end_profiling()
            if profile_path:
                print(f"\nORT profile saved: {profile_path}")

        # Total time
        total_time = time.time() - start_time
        non_inference = total_time - init_time - total_inference
        print("\n" + "=" * 60)
        print("Inference completed!")
        print(f"Total time: {total_time:.3f}s")
        print(f"  - Model initialization: {init_time:.3f}s")
        print(f"  - Inference (avg): {avg_inference:.3f}s")
        print(f"  - Post-processing: {non_inference:.3f}s")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
