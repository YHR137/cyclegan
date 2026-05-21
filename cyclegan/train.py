import os
import argparse
import itertools
import torch
import torch.nn as nn
from torch.optim import Adam
from models import Generator, Discriminator
from dataset import create_dataloader
from utils import ImagePool, update_learning_rate, save_checkpoint, save_images
from config import Config

def train():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataroot', type=str, default=Config.dataroot)
    parser.add_argument('--name', type=str, default=Config.name)
    parser.add_argument('--model', type=str, default=Config.model)
    parser.add_argument('--batch_size', type=int, default=Config.batch_size)
    parser.add_argument('--load_size', type=int, default=Config.load_size)
    parser.add_argument('--crop_size', type=int, default=Config.crop_size)
    parser.add_argument('--n_epochs', type=int, default=Config.n_epochs)
    parser.add_argument('--n_epochs_decay', type=int, default=Config.n_epochs_decay)
    parser.add_argument('--lr', type=float, default=Config.lr)
    parser.add_argument('--gpu_ids', type=str, default='')
    opt = parser.parse_args()
    # 合并默认配置
    for k, v in vars(Config).items():
        if not hasattr(opt, k):
            setattr(opt, k, v)

    device = torch.device('cuda:0' if torch.cuda.is_available() and opt.gpu_ids != '' else 'cpu')
    print(f"Using device: {device}")

    # 数据加载器
    train_loader = create_dataloader(opt, 'train')

    # 初始化模型
    G_A2B = Generator(opt.input_nc, opt.output_nc, opt.ngf, opt.n_residual_blocks).to(device)
    G_B2A = Generator(opt.output_nc, opt.input_nc, opt.ngf, opt.n_residual_blocks).to(device)
    D_A = Discriminator(opt.input_nc, opt.ndf).to(device)
    D_B = Discriminator(opt.output_nc, opt.ndf).to(device)

    # 损失函数
    criterion_GAN = nn.MSELoss()
    criterion_cycle = nn.L1Loss()
    criterion_identity = nn.L1Loss()

    # 优化器
    optimizer_G = Adam(itertools.chain(G_A2B.parameters(), G_B2A.parameters()),
                       lr=opt.lr, betas=(opt.beta1, 0.999))
    optimizer_D_A = Adam(D_A.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
    optimizer_D_B = Adam(D_B.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))

    # 图像缓冲区
    fake_A_pool = ImagePool(opt.pool_size)
    fake_B_pool = ImagePool(opt.pool_size)

    # 保存路径
    save_dir = os.path.join(opt.checkpoint_dir, opt.name)
    img_dir = os.path.join(opt.results_dir, opt.name)
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)

    total_epochs = opt.n_epochs + opt.n_epochs_decay

    for epoch in range(1, total_epochs + 1):
        lr = update_learning_rate(optimizer_G, epoch, opt.n_epochs, opt.n_epochs_decay, opt.lr)
        update_learning_rate(optimizer_D_A, epoch, opt.n_epochs, opt.n_epochs_decay, opt.lr)
        update_learning_rate(optimizer_D_B, epoch, opt.n_epochs, opt.n_epochs_decay, opt.lr)

        for i, data in enumerate(train_loader):
            real_A = data['A'].to(device)
            real_B = data['B'].to(device)
            batch_size = real_A.size(0)

            # 目标标签
            real_label = torch.ones(batch_size, 1, 30, 30).to(device)
            fake_label = torch.zeros(batch_size, 1, 30, 30).to(device)

            # ---------- 训练生成器 ----------
            G_A2B.train()
            G_B2A.train()
            D_A.eval()
            D_B.eval()

            # 生成图像
            fake_B = G_A2B(real_A)
            fake_A = G_B2A(real_B)

            # 对抗损失
            loss_G_A2B = criterion_GAN(D_B(fake_B), real_label)
            loss_G_B2A = criterion_GAN(D_A(fake_A), real_label)

            # 循环一致性损失
            rec_A = G_B2A(fake_B)
            rec_B = G_A2B(fake_A)
            loss_cycle_A = criterion_cycle(rec_A, real_A) * opt.lambda_cycle
            loss_cycle_B = criterion_cycle(rec_B, real_B) * opt.lambda_cycle

            # 身份损失
            idt_B = G_A2B(real_B)
            idt_A = G_B2A(real_A)
            loss_idt_B = criterion_identity(idt_B, real_B) * opt.lambda_identity
            loss_idt_A = criterion_identity(idt_A, real_A) * opt.lambda_identity

            # 总生成器损失
            loss_G = loss_G_A2B + loss_G_B2A + loss_cycle_A + loss_cycle_B + loss_idt_B + loss_idt_A

            optimizer_G.zero_grad()
            loss_G.backward()
            optimizer_G.step()

            # ---------- 训练判别器 A ----------
            D_A.train()
            # 真实图像判别
            pred_real_A = D_A(real_A)
            loss_D_A_real = criterion_GAN(pred_real_A, real_label)
            # 生成图像判别（使用缓冲区）
            fake_A_buffer = fake_A_pool.query(fake_A.detach())
            pred_fake_A = D_A(fake_A_buffer)
            loss_D_A_fake = criterion_GAN(pred_fake_A, fake_label)
            loss_D_A = (loss_D_A_real + loss_D_A_fake) * 0.5
            optimizer_D_A.zero_grad()
            loss_D_A.backward()
            optimizer_D_A.step()

            # ---------- 训练判别器 B ----------
            D_B.train()
            pred_real_B = D_B(real_B)
            loss_D_B_real = criterion_GAN(pred_real_B, real_label)
            fake_B_buffer = fake_B_pool.query(fake_B.detach())
            pred_fake_B = D_B(fake_B_buffer)
            loss_D_B_fake = criterion_GAN(pred_fake_B, fake_label)
            loss_D_B = (loss_D_B_real + loss_D_B_fake) * 0.5
            optimizer_D_B.zero_grad()
            loss_D_B.backward()
            optimizer_D_B.step()

            if i % 100 == 0:
                print(f"Epoch [{epoch}/{total_epochs}] Batch {i} Loss_G: {loss_G.item():.4f}, Loss_D_A: {loss_D_A.item():.4f}, Loss_D_B: {loss_D_B.item():.4f}")
                # 保存一组对比图
                visuals = {
                    'real_A': real_A, 'fake_B': fake_B, 'rec_A': rec_A,
                    'real_B': real_B, 'fake_A': fake_A, 'rec_B': rec_B
                }
                save_images(visuals, img_dir, epoch, i)

        # 每 save_epoch_freq 保存一次模型
        if epoch % opt.save_epoch_freq == 0:
            save_checkpoint({
                'epoch': epoch,
                'G_A2B': G_A2B.state_dict(),
                'G_B2A': G_B2A.state_dict(),
                'D_A': D_A.state_dict(),
                'D_B': D_B.state_dict(),
                'optimizer_G': optimizer_G.state_dict(),
            }, os.path.join(save_dir, f"model_epoch_{epoch}.pth"))
            print(f"Checkpoint saved at epoch {epoch}")

    print("Training finished.")

if __name__ == '__main__':
    train()