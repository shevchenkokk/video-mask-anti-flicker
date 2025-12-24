import torch
from torchvision import models, transforms as T
from torchvision.models.segmentation import DeepLabV3_ResNet101_Weights
from tqdm import tqdm
import numpy as np


def get_device():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    return device


def load_model(device):
    print(f"Загружаем модель DeepLabV3 на {device}...")
    model = models.segmentation.deeplabv3_resnet101(
        weights=models.segmentation.DeepLabV3_ResNet101_Weights.DEFAULT
    ).to(device)
    model.eval()
    return model


def get_transform():
    return T.Compose([
        T.ToPILImage(),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_inference(frame, model, device, transform, output_type='mask', target_class=12):
    """
    Выполняет инференс на одном кадре.
    output_type: 'mask' (бинарная маска) или 'prob' (вероятность целевого класса)
    """
    input_tensor = transform(frame).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(input_tensor)['out'][0] # (C, H, W)
    
    if output_type == 'mask':
        return output.argmax(0).byte().cpu().numpy()
    elif output_type == 'prob':
        # применяем Softmax для получения вероятностей
        probs = torch.nn.functional.softmax(output, dim=0)
        # возвращаем вероятность только целевого класса
        return probs[target_class].cpu().numpy()


def process_video(frames, model, device, output_type='mask', target_class=12):
    transform = get_transform()
    results = []
    print(f"Запуск сегментации (режим={output_type})...")
    for frame in tqdm(frames):
        res = get_inference(frame, model, device, transform, output_type, target_class)
        results.append(res)
    return np.array(results)
