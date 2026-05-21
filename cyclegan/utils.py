import os
import random
import torch
from PIL import Image
import torchvision.transforms as transforms

class ImagePool:
    """存储历史生成图像，以稳定判别器训练"""
    def __init__(self, pool_size=50):
        self.pool_size = pool_size
        self.images = []

    def query(self, images):
        if self.pool_size == 0:
            return images
        return_images = []
        for image in images:
            image = torch.unsqueeze(image, 0)
            if len(self.images) < self.pool_size:
                self.images.append(image)
                return_images.append(image)
            else:
                p = random.uniform(0, 1)
                if p > 0.5:   # 50%概率使用历史图像
                    random_id = random.randint(0, self.pool_size - 1)
                    tmp = self.images[random_id].clone()
                    self.images[random_id] = image
                    return_images.append(tmp)
                else:
                    return_images.append(image)
        return torch.cat(return_images, 0)


def update_learning_rate(optimizer, epoch, n_epochs, n_epochs_decay, initial_lr):
    """学习率线性衰减至0"""
    if epoch < n_epochs:
        lr = initial_lr
    else:
        lr = initial_lr * (1.0 - (epoch - n_epochs) / n_epochs_decay)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr


def save_checkpoint(state, filename):
    torch.save(state, filename)


def tensor_to_image(tensor):
    """将[-1,1]的Tensor转换为PIL图像"""
    tensor = tensor.detach().cpu().clone()
    tensor = tensor * 0.5 + 0.5
    tensor = tensor.clamp(0, 1)
    return transforms.ToPILImage()(tensor)


def save_images(visuals, save_dir, epoch, i):
    """保存生成图像用于观察训练过程"""
    for label, image_tensor in visuals.items():
        image_tensor = image_tensor.detach().cpu()
        img = tensor_to_image(image_tensor[0])
        img_path = os.path.join(save_dir, f"{label}_epoch{epoch}_iter{i}.png")
        img.save(img_path)