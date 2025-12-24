import cv2
import numpy as np


def get_video_frames(video_path, max_size=640):
    cap = cv2.VideoCapture(video_path)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # cчитаем новые размеры с сохранением пропорций
    if max(orig_w, orig_h) > max_size:
        scale = max_size / max(orig_w, orig_h)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
    else:
        new_w, new_h = orig_w, orig_h

    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if (new_w, new_h) != (orig_w, orig_h):
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        # конвертация BGR -> RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    return frames


def calculate_iou(mask1, mask2, target_class=None):
    if target_class is not None:
        m1 = (mask1 == target_class)
        m2 = (mask2 == target_class)
    else:
        m1 = mask1.astype(bool)
        m2 = mask2.astype(bool)

    intersection = np.logical_and(m1, m2).sum()
    union = np.logical_or(m1, m2).sum()
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return intersection / union


def evaluate_stability(masks, target_class=None):
    ious = []
    for i in range(len(masks) - 1):
        iou = calculate_iou(masks[i], masks[i+1], target_class)
        ious.append(iou)
    return ious


def create_comparison_video(frames, masks_raw, masks_smooth, output_path='comparison.mp4', target_class=None):
    if len(frames) == 0:
        print("Нет кадров для сохранения")
        return

    height, width, _ = frames[0].shape
    # используем avc1 (H.264) для совместимости с браузерами/macOS
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(output_path, fourcc, 30.0, (width * 2, height))
    
    print(f"Сохранение видео в {output_path}...")
    for i in range(len(frames)):
        frame_rgb = frames[i].copy()
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        
        # --- Raw Mask (Left) ---
        if target_class is not None:
            mask_r = (masks_raw[i] == target_class).astype(np.uint8)
        else:
            mask_r = (masks_raw[i] > 0).astype(np.uint8)
            
        if mask_r.shape != (height, width):
            mask_r = cv2.resize(mask_r, (width, height), interpolation=cv2.INTER_NEAREST)
            
        # накладываем красную маску (полупрозрачную)
        overlay_r = frame_bgr.copy()
        overlay_r[mask_r == 1] = (0, 0, 255) # Red
        
        # смешиваем: там где маска, будет смесь красного и оригинала. Где нет - оригинал.
        combined_r = cv2.addWeighted(overlay_r, 0.4, frame_bgr, 0.6, 0)
        
        # --- Smoothed Mask (Right) ---
        if target_class is not None:
            mask_s = (masks_smooth[i] == target_class).astype(np.uint8)
        else:
            mask_s = (masks_smooth[i] > 0).astype(np.uint8)
        
        if mask_s.shape != (height, width):
            mask_s = cv2.resize(mask_s, (width, height), interpolation=cv2.INTER_NEAREST)

        # накладываем зеленую маску (полупрозрачную) для результата
        overlay_s = frame_bgr.copy()
        overlay_s[mask_s == 1] = (0, 255, 0) # Green
        
        combined_s = cv2.addWeighted(overlay_s, 0.4, frame_bgr, 0.6, 0)

        # добавляем подписи
        cv2.putText(combined_r, "BEFORE (Raw)", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(combined_s, "AFTER (Smoothed)", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # объединение (слева - до, справа - после)
        final_frame = np.hstack((combined_r, combined_s))
        out.write(final_frame)

    out.release()
    print("Готово.")