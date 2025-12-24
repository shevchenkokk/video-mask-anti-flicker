import numpy as np
import cv2
from tqdm import tqdm


def smooth_masks_median(masks, window_size=5):
    """Медианное сглаживание бинарных масок (оптимизированное)"""
    print(f"Применение медианного сглаживания (окно={window_size})...")
    
    n_frames = len(masks)
    pad = window_size // 2
    masks_int = masks.astype(np.int8)
    
    # векторизованный подход: создаём стек окон
    smoothed_masks = np.zeros_like(masks, dtype=np.uint8)
    
    for i in range(n_frames):
        start = max(0, i - pad)
        end = min(n_frames, i + pad + 1)
        current_threshold = (end - start) // 2 + 1
        window_sum = np.sum(masks_int[start:end], axis=0)
        smoothed_masks[i] = (window_sum >= current_threshold).astype(np.uint8)
        
    return smoothed_masks


def smooth_probs_mean(probs, window_size=5, threshold=0.5):
    """Усреднение вероятностей во времени"""
    print(f"Применение вероятностного сглаживания (окно={window_size})...")
    
    T_len, H, W = probs.shape
    pad = window_size // 2
    smoothed_masks = np.zeros((T_len, H, W), dtype=np.uint8)

    for i in range(T_len):
        start = max(0, i - pad)
        end = min(T_len, i + pad + 1)
        mean_prob = np.mean(probs[start:end], axis=0)
        smoothed_masks[i] = (mean_prob > threshold).astype(np.uint8)
        
    return smoothed_masks


def smooth_probs_motion_weighted(probs, frames, window_size=5, threshold=0.5):
    """Сглаживание с весами, зависящими от движения (Optical Flow)"""
    T_len, H, W = probs.shape
    pad = window_size // 2
    
    print(f"Применение сглаживания с учетом движения (окно={window_size})...")
    
    # расчет оптического потока (магнитуды)
    flow_mags = np.zeros((T_len, H, W), dtype=np.float32)
    prev_gray = cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY)
    
    for i in range(1, len(frames)):
        curr_gray = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        flow_mag_orig = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
        flow_mags[i] = cv2.resize(flow_mag_orig, (W, H))
        prev_gray = curr_gray

    # взвешенное сглаживание
    smoothed_masks = np.zeros((T_len, H, W), dtype=np.uint8)
    
    for i in range(T_len):
        start = max(0, i - pad)
        end = min(T_len, i + pad + 1)
        
        window_probs = probs[start:end]
        window_size_actual = end - start
        
        # рассчитываем веса
        weights = np.zeros((window_size_actual, H, W), dtype=np.float32)
        for idx, j in enumerate(range(start, end)):
            p1, p2 = min(i, j), max(i, j)
            if p1 == p2:
                weights[idx] = 1.0
            else:
                motion_dist = np.sum(flow_mags[p1:p2], axis=0)
                weights[idx] = np.exp(-0.1 * motion_dist)
        
        weighted_sum = np.sum(window_probs * weights, axis=0)
        weights_sum = np.sum(weights, axis=0)
        weights_sum[weights_sum == 0] = 1.0
        
        mean_prob = weighted_sum / weights_sum
        smoothed_masks[i] = (mean_prob > threshold).astype(np.uint8)

    return smoothed_masks