import argparse
import torch
from PIL import Image
import torchvision.transforms as transforms
from models import Generator
from config import Config

def inference():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, help='Path to G_A2B.pth')
    parser.add_argument('--input', type=str, required=True, help='Input image path')
    parser.add_argument('--output', type=str, default='output.jpg', help='Output image path')
    parser.add_argument('--load_size', type=int, default=Config.load_size)
    parser.add_argument('--crop_size', type=int, default=Config.crop_size)
    parser.add_argument('--gpu_ids', type=str, default='')
    opt = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() and opt.gpu_ids != '' else 'cpu')

    # 加载生成器
    model = Generator(input_nc=3, output_nc=3, ngf=64, n_residual_blocks=9).to(device)
    state_dict = torch.load(opt.model_path, map_location=device)
    # 兼容不同保存方式
    if 'G_A2B' in state_dict:
        model.load_state_dict(state_dict['G_A2B'])
    else:
        model.load_state_dict(state_dict)
    model.eval()

    # 预处理
    transform = transforms.Compose([
        transforms.Resize(opt.load_size, transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(opt.crop_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    image = Image.open(opt.input).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output_tensor = model(input_tensor)

    # 后处理
    output_tensor = output_tensor.squeeze(0).cpu()
    output_tensor = output_tensor * 0.5 + 0.5
    output_tensor = output_tensor.clamp(0, 1)
    output_image = transforms.ToPILImage()(output_tensor)
    output_image.save(opt.output)
    print(f"Stylized image saved to {opt.output}")

if __name__ == '__main__':
    inference()