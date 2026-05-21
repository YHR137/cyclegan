class Config:
    # 数据
    dataroot = "./data"
    load_size = 256
    crop_size = 256
    batch_size = 4
    num_workers = 2

    # 模型
    input_nc = 3
    output_nc = 3
    ngf = 64          # 生成器第一层通道数
    ndf = 64          # 判别器第一层通道数
    n_residual_blocks = 9

    # 训练
    name = "vangogh_cyclegan"
    model = "cycle_gan"
    lr = 0.0002
    n_epochs = 50
    n_epochs_decay = 50
    beta1 = 0.5       # Adam beta1
    lambda_cycle = 10.0
    lambda_identity = 5.0

    # 其他
    gpu_ids = []      # 默认为CPU，如用GPU可设为[0]
    pool_size = 50    # 图像缓冲区大小
    save_epoch_freq = 10
    checkpoint_dir = "./checkpoints"
    results_dir = "./results"