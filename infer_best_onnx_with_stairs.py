"""
使用 best_simplified.onnx 模型进行语义分割推理
"""

import onnxruntime as ort
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
import argparse
import time

# ADE20K 150类标签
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
    """Generate fixed palette for ADE20K 150 classes"""
    np.random.seed(42)
    palette = []
    for i in range(150):
        palette.append([
            int(np.random.randint(50, 256)),
            int(np.random.randint(50, 256)),
            int(np.random.randint(50, 256))
        ])
    return np.array(palette, dtype=np.uint8)


# ===================== ONNX Inference Class =====================
class BestONNXInferencer:
    """ONNX model inferencer using best_simplified.onnx"""
    
    def __init__(self, onnx_path, input_size=(512, 512), num_classes=150):
        self.onnx_path = onnx_path
        self.input_size = input_size
        self.num_classes = num_classes
        self.palette = generate_ade20k_palette()
        
        print(f"Loading ONNX model: {onnx_path}")
        self.session = ort.InferenceSession(
            onnx_path,
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        
        # 显示实际使用的执行提供者
        available_providers = self.session.get_providers()
        if 'CUDAExecutionProvider' in available_providers:
            print(f"✓ Using GPU (CUDA) for inference")
        else:
            print(f"✓ Using CPU for inference")
        print(f"Available providers: {available_providers}")
        
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        
        print(f"Input name: {self.input_name}")
        print(f"Input shape: {self.session.get_inputs()[0].shape}")
        print(f"Output name: {self.output_name}")
        print(f"Output shape: {self.session.get_outputs()[0].shape}")
    
    def preprocess(self, image_path):
        """Image preprocessing"""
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
        """Post-process output"""
        if len(output.shape) == 4 and output.shape[1] == self.num_classes:
            pred_mask = np.argmax(output[0], axis=0)
        elif len(output.shape) == 4 and output.shape[-1] == self.num_classes:
            pred_mask = np.argmax(output[0], axis=-1)
        else:
            raise ValueError(f"Unsupported output shape: {output.shape}")
        
        pred_mask_resized = cv2.resize(
            pred_mask.astype(np.uint8),
            (self.original_size[1], self.original_size[0]),
            interpolation=cv2.INTER_NEAREST
        )
        
        return pred_mask_resized
    
    def predict(self, image_path):
        """Perform prediction"""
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
        """Get class statistics"""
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
                'percentage': round(percentage, 2)
            })
        
        stats = sorted(stats, key=lambda x: x['pixel_count'], reverse=True)
        return stats
    
    def visualize(self, image, pred_mask, save_path=None):
        """Visualize segmentation results"""
        # Use English to avoid encoding issues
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
        
        plt.close()


def main():
    parser = argparse.ArgumentParser(description='Inference using best_simplified.onnx')
    parser.add_argument('--model', type=str, default='model_onnx/best/best_simplified.onnx', help='ONNX model path')
    parser.add_argument('--image', type=str, required=True, help='Input image path')
    parser.add_argument('--output-dir', type=str, default='onnx_results', help='Output directory')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    total_start = time.time()
    
    print("=" * 60)
    print("Initializing Best ONNX Inferencer...")
    print("=" * 60)
    
    init_start = time.time()
    inferencer = BestONNXInferencer(
        onnx_path=args.model,
        input_size=(512, 512),
        num_classes=150
    )
    init_time = time.time() - init_start
    print(f"Model initialization time: {init_time:.3f}s")
    
    print("\n" + "=" * 60)
    print("Running inference...")
    print("=" * 60)
    
    pred_mask, original_image = inferencer.predict(args.image)
    
    print("\n" + "=" * 60)
    print("Class Statistics (Top 10):")
    print("=" * 60)
    
    stats = inferencer.get_class_statistics(pred_mask)
    for i, stat in enumerate(stats[:10], 1):
        print(f"{i:2d}. {stat['class_name']:20s} | "
              f"Pixels: {stat['pixel_count']:8d} | "
              f"Percentage: {stat['percentage']:5.2f}%")
    
    image_name = os.path.splitext(os.path.basename(args.image))[0]
    
    # Save segmentation result
    save_path = os.path.join(args.output_dir, f'{image_name}_segmentation.png')
    inferencer.visualize(original_image, pred_mask, save_path=save_path)
    
    total_time = time.time() - total_start
    
    print("\n" + "=" * 60)
    print("Inference completed!")
    print(f"Total execution time: {total_time:.3f}s")
    print("=" * 60)


if __name__ == '__main__':
    main()
