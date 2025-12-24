import os
import argparse
import matplotlib.pyplot as plt
import urllib.request
import numpy as np

from utils import get_video_frames, evaluate_stability, create_comparison_video
from segmentation import load_model, process_video, get_device
from smoothing import smooth_masks_median, smooth_probs_mean, smooth_probs_motion_weighted


def download_sample_video(path):
    print("Скачивание тестового видео...")
    url = 'https://github.com/intel-iot-devkit/sample-videos/raw/master/person-bicycle-car-detection.mp4'
    try:
        urllib.request.urlretrieve(url, path)
        print("Скачивание завершено.")
    except Exception as e:
        print(f"Ошибка при скачивании: {e}")


def main():
    parser = argparse.ArgumentParser(description="Anti-flicker Video Segmentation")
    parser.add_argument('--video', type=str, default='data/sample.mp4', help='Path to input video')
    parser.add_argument('--output', type=str, default='data/result.mp4', help='Path to output video')
    parser.add_argument('--window', type=int, default=5, help='Smoothing window size')
    parser.add_argument('--method', type=str, choices=['median', 'prob', 'motion'], default='prob', 
                        help='Smoothing method: "median", "prob" (mean), or "motion" (weighted by flow)')
    parser.add_argument('--class_id', type=int, default=15, help='Target class ID (15=Person for DeepLabV3)')
    args = parser.parse_args()

    os.makedirs('data', exist_ok=True)

    video_path = args.video
    if not os.path.exists(video_path) and video_path == 'data/sample.mp4':
        download_sample_video(video_path)
    
    if not os.path.exists(video_path):
        print(f"Видео {video_path} не найдено.")
        return

    # 1. загрузка видео
    print(f"Загрузка {video_path}...")
    frames = get_video_frames(video_path)

    # 2. сегментация
    device = get_device()
    model = load_model(device)
    
    # выбираем режим в зависимости от метода сглаживания
    if args.method in ['prob', 'motion']:
        # получаем вероятности
        raw_data = process_video(frames, model, device, output_type='prob', target_class=args.class_id)
        # для метрик нам нужны бинарные маски "до"
        raw_masks = (raw_data > 0.5).astype(np.uint8)
    else:
        # получаем сразу маски (int)
        raw_masks = process_video(frames, model, device, output_type='mask', target_class=args.class_id)
        raw_data = raw_masks

    # 3. сглаживание
    if args.method == 'prob':
        smoothed_masks = smooth_probs_mean(raw_data, window_size=args.window)
    elif args.method == 'motion':
        smoothed_masks = smooth_probs_motion_weighted(raw_data, frames, window_size=args.window)
    else:
        smoothed_masks = smooth_masks_median(raw_data, window_size=args.window)

    # 4. метрики
    # передаем None, так как маски уже бинарные (0 и 1)
    iou_raw = evaluate_stability(raw_masks, target_class=None)
    iou_smooth = evaluate_stability(smoothed_masks, target_class=None)
    
    if len(iou_raw) > 0:
        avg_raw = sum(iou_raw)/len(iou_raw)
        avg_smooth = sum(iou_smooth)/len(iou_smooth)
        improvement = (avg_smooth - avg_raw) / avg_raw * 100 if avg_raw > 0 else 0
        
        print(f"Average IoU (Raw): {avg_raw:.4f}")
        print(f"Average IoU (Smoothed): {avg_smooth:.4f}")
        print(f"Stability Improvement: {improvement:.2f}%")

    # 5. визуализация
    plt.figure(figsize=(10, 5))
    plt.plot(iou_raw, label=f'Raw (Avg: {avg_raw:.3f})', alpha=0.5, color='red')
    plt.plot(iou_smooth, label=f'Smoothed ({args.method}, Avg: {avg_smooth:.3f})', linewidth=2, color='green')
    plt.legend()
    plt.title(f"Анализ стабильности (Метод: {args.method})")
    plt.xlabel("Кадр")
    plt.ylabel("IoU")
    plt.grid(True, alpha=0.3)
    plt.savefig('data/stability_plot.png')
    print("График сохранен в data/stability_plot.png")

    # 6. сохранение видео
    # передаем target_class=None, так как маски уже бинаризованы
    create_comparison_video(frames, raw_masks, smoothed_masks, args.output, target_class=None)


if __name__ == "__main__":
    main()
