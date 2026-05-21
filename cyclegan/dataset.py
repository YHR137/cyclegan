import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

class UnpairedDataset(Dataset):
    def __init__(self, root, phase='train', load_size=256, crop_size=256):
        self.dir_A = os.path.join(root, phase + 'A')
        self.dir_B = os.path.join(root, phase + 'B')
        self.A_paths = sorted([os.path.join(self.dir_A, f) for f in os.listdir(self.dir_A)
                               if f.endswith(('.jpg', '.png', '.jpeg'))])
        self.B_paths = sorted([os.path.join(self.dir_B, f) for f in os.listdir(self.dir_B)
                               if f.endswith(('.jpg', '.png', '.jpeg'))])
        self.A_size = len(self.A_paths)
        self.B_size = len(self.B_paths)

        # 训练时使用随机裁剪和翻转，测试时仅resize
        if phase == 'train':
            self.transform = transforms.Compose([
                transforms.Resize(load_size, transforms.InterpolationMode.BICUBIC),
                transforms.RandomCrop(crop_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(load_size, transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(crop_size),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])

    def __getitem__(self, index):
        # 随机选取B域图像，实现非配对
        A_path = self.A_paths[index % self.A_size]
        B_path = self.B_paths[random.randint(0, self.B_size - 1)]
        A_img = Image.open(A_path).convert('RGB')
        B_img = Image.open(B_path).convert('RGB')
        A = self.transform(A_img)
        B = self.transform(B_img)
        return {'A': A, 'B': B, 'A_paths': A_path, 'B_paths': B_path}

    def __len__(self):
        return max(self.A_size, self.B_size)


def create_dataloader(opt, phase='train'):
    dataset = UnpairedDataset(opt.dataroot, phase=phase,
                              load_size=opt.load_size,
                              crop_size=opt.crop_size)
    shuffle = (phase == 'train')
    return DataLoader(dataset, batch_size=opt.batch_size,
                      shuffle=shuffle, num_workers=opt.num_workers)