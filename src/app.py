import streamlit as st
import cv2
import tempfile
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

from segmentation import load_model, get_transform, get_inference, get_device
from smoothing import smooth_masks_median, smooth_probs_mean, smooth_probs_motion_weighted
from utils import get_video_frames, evaluate_stability, create_comparison_video

st.set_page_config(page_title="Anti-Flicker Video Mask", layout="wide")


@st.cache_resource
def get_cached_model():
    device = get_device()
    model = load_model(device)
    return model, device


def main():
    st.title("🎥 Система временной стабилизации масок (Anti-flicker)")
    st.markdown("Загрузите видео для стабилизации масок сегментации с помощью временного сглаживания.")

    # настройки боковой панели
    st.sidebar.header("Настройки")
    method = st.sidebar.selectbox(
        "Метод сглаживания",
        ["Медианное сглаживание", "Вероятностное сглаживание", "Сглаживание с учетом движения"]
    )
    
    window_size = st.sidebar.slider("Размер окна", min_value=3, max_value=25, value=5, step=2)
    target_class = st.sidebar.number_input("Целевой класс (Pascal VOC)", value=12, help="12 - Собака")
    # загрузчик файлов
    uploaded_file = st.file_uploader("Выберите видеофайл", type=["mp4", "avi", "mov"])

    if uploaded_file is not None:
        # сохраняем во временный файл
        tfile = tempfile.NamedTemporaryFile(delete=False) 
        tfile.write(uploaded_file.read())
        video_path = tfile.name

        # показываем оригинальное видео
        st.subheader("Оригинальное видео")
        st.video(video_path)

        if st.button("Начать обработку"):
            model, device = get_cached_model()
            transform = get_transform()

            # загрузка кадров
            with st.spinner("Загрузка кадров видео..."):
                frames = get_video_frames(video_path)
            
            st.info(f"Загружено {len(frames)} кадров.")

            # инференс
            st.write("Выполнение сегментации...")
            progress_bar = st.progress(0)
            
            probs = []
            for i, frame in enumerate(frames):
                # получаем вероятность целевого класса
                prob = get_inference(frame, model, device, transform, output_type='prob', target_class=target_class)
                probs.append(prob)
                progress_bar.progress((i + 1) / len(frames))
            
            probs = np.array(probs)
            raw_masks_binary = (probs > 0.3).astype(np.uint8)
            
            # сглаживание
            st.write(f"Применяем метод: {method}...")
            
            if method == "Медианное сглаживание":
                smoothed_masks = smooth_masks_median(raw_masks_binary, window_size=window_size)
            elif method == "Вероятностное сглаживание":
                smoothed_masks = smooth_probs_mean(probs, window_size=window_size)
            elif method == "Сглаживание с учетом движения":
                with st.spinner("Вычисление оптического потока и сглаживание..."):
                    smoothed_masks = smooth_probs_motion_weighted(probs, frames, window_size=window_size)

            # оценка стабильности
            iou_raw = evaluate_stability(raw_masks_binary)
            iou_smooth = evaluate_stability(smoothed_masks)
            
            avg_raw = np.mean(iou_raw)
            avg_smooth = np.mean(iou_smooth)
            improvement = (avg_smooth - avg_raw) / avg_raw * 100

            # отображение метрик
            col1, col2, col3 = st.columns(3)
            col1.metric("Стабильность исходных масок (IoU)", f"{avg_raw:.4f}")
            col2.metric("Стабильность сглаженных масок (IoU)", f"{avg_smooth:.4f}")
            col3.metric("Улучшение", f"{improvement:.2f}%")
        
            # график
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(iou_raw, label='Raw', alpha=0.5, color='red', linestyle='--')
            ax.plot(iou_smooth, label='Smoothed', alpha=0.8, color='green')
            ax.set_title("Стабильность IoU между кадрами")
            ax.set_xlabel("Кадр")
            ax.set_ylabel("IoU")
            ax.legend()
            st.pyplot(fig)

            # генерация сравнительного видео
            st.write("Генерация сравнительного видео...")
            output_path = os.path.join(tempfile.gettempdir(), "comparison.mp4")
            create_comparison_video(frames, raw_masks_binary, smoothed_masks, output_path=output_path, target_class=None)
            
            st.subheader("Результат (Слева: Raw, Справа: Smoothed)")
            st.video(output_path)
            
            # удаление временного файла
            os.unlink(video_path)


if __name__ == "__main__":
    main()
