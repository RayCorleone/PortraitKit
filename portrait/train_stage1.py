import os
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import MultiStepLR

from src.train.config.train_config import TrainConfig
from src.train.dataset import FramesDataset, DatasetRepeater
from src.train.util import safe_collate, cur_time, send_email
from src.train.stage1_gan import Stage1Generator, Stage1Discriminator
# from src.train.stage1_gan2 import Stage1Generator, Stage1Discriminator


video_dirs = [
    "../data/screened/VFHQ_train",        # VFHQ (Train)               4840 /    5065
    "../data/screened/Voxceleb2_test",    # Voxceleb2 (Test)          36237 /   36237
    "../data/screened/TalkingHead_train", # TalkingHead-1KH (Train)  427496 /  442976
    "../data/screened/Voxceleb2_train",   # Voxceleb2 (Train)       1091716 / 1092009
]
image_dirs=[
    "../data/screened/AAHQ",      # AAHQ       19785  /  23763
    "../data/screened/Danbooru",  # Danbooru  125782  / 302652
    "../data/screened/WikiArt"    # WikiArt     3654  /  10170
]


def _init_dataloders(configs):
    train_dataset = FramesDataset(video_dirs, image_dirs, is_train=True,
        cross_id=configs.cross_id, align_ratio=configs.align_ratio,
        random_seed=configs.random_seed, test_size=configs.test_split,
        video_repeat_times=configs.video_repeat_times,)
    if configs.dataset_repeat_times > 1:
        train_dataset = DatasetRepeater(train_dataset, num_repeats = configs.dataset_repeat_times)
    train_loader = DataLoader(train_dataset, batch_size=configs.batch_size, drop_last=False, collate_fn=safe_collate)

    test_dataset = FramesDataset(video_dirs, image_dirs, is_train=False,
        cross_id=configs.cross_id, align_ratio=configs.align_ratio,
        random_seed=configs.random_seed, test_size=configs.test_split,
        video_repeat_times=1,)
    test_loader = DataLoader(test_dataset, batch_size=configs.batch_size, drop_last=False, collate_fn=safe_collate)

    return train_loader, test_loader


def _load_checkpoint(ckpt_dir, stage1_D, stage1_G, optim_D_global,optim_G_motion,optim_G_feature,optim_G_warping,optim_G_generator):
    # 从ckpt_dir中选择加载epoch数最大的
    ckpt_files = os.listdir(ckpt_dir)
    max_epoch = max([int(file.split('_')[-1].split('.')[0]) for file in ckpt_files])
    ckpt_path = os.path.join(ckpt_dir, f'ckpt_{max_epoch}.pth.tar')
    ckpt_dict = torch.load(ckpt_path, weights_only=False)

    stage1_D.load_state_dict(ckpt_dict['stage1_D'])
    stage1_G.load_state_dict(ckpt_dict['stage1_G'])
    if hasattr(stage1_G, 'disc_global'): # (NOTE 记得重新赋值stage1_G.disc_global=stage1_D.disc_global)
        delattr(stage1_G, 'disc_global')
    stage1_G.disc_global = stage1_D.disc_global

    optim_D_global.load_state_dict(ckpt_dict['optim_D_global'])
    optim_G_motion.load_state_dict(ckpt_dict['optim_G_motion'])
    optim_G_feature.load_state_dict(ckpt_dict['optim_G_feature'])
    optim_G_warping.load_state_dict(ckpt_dict['optim_G_warping'])
    optim_G_generator.load_state_dict(ckpt_dict['optim_G_generator'])

    return ckpt_dict['epoch'], ckpt_dict['val_loss']


def _save_checkpoint(ckpt_dir, ckpt_dict):
    epoch = ckpt_dict['epoch']
    cpk_path = os.path.join(ckpt_dir, f'ckpt_{epoch}.pth.tar')
    torch.save(ckpt_dict, cpk_path)


train_config = TrainConfig()
loss_log_file = open(os.path.join("./logs", 'loss_log.txt'), 'a')    # loss的log文件
train_ckpt_dir = os.path.join(train_config.checkpoint_root, "train_ckpt")   # ckpt保存地址
img_ckpt_dir = os.path.join(train_config.checkpoint_root, "img_ckpt")   # 生成图像保存地址
os.makedirs(img_ckpt_dir, exist_ok=True)
os.makedirs(train_ckpt_dir, exist_ok=True)

train_loader, test_loader = _init_dataloders(train_config)

stage1_D = Stage1Discriminator(configs=train_config)
stage1_G = Stage1Generator(disc_global=stage1_D.disc_global, configs=train_config)

optim_D_global  = torch.optim.Adam(stage1_D.disc_global.parameters(), lr=train_config.lr_disc_global)
optim_G_motion  = torch.optim.Adam(stage1_G.motion_extractor.parameters(), lr=train_config.lr_motion_extractor)
optim_G_feature = torch.optim.Adam(stage1_G.appearance_extractor.parameters(), lr=train_config.lr_appearance_extractor)
optim_G_warping = torch.optim.Adam(stage1_G.warping_module.parameters(), lr=train_config.lr_warping_module)
optim_G_generator = torch.optim.Adam(stage1_G.spade_generator.parameters(), lr=train_config.lr_spade_generator)

if train_config.load_ckpt and os.path.exists(train_ckpt_dir) and len(os.listdir(train_ckpt_dir)) != 0:
    s_epoch, best_val_loss = _load_checkpoint(train_ckpt_dir, stage1_D, stage1_G, optim_D_global, optim_G_motion, optim_G_feature, optim_G_warping, optim_G_generator)
else:
    s_epoch, best_val_loss = 0, float('inf')

scheduler_D_global = MultiStepLR(optim_D_global, train_config.epoch_milestones, gamma=0.5, last_epoch=s_epoch - 1)
scheduler_G_motion = MultiStepLR(optim_G_motion, train_config.epoch_milestones, gamma=0.5, last_epoch=s_epoch - 1)
scheduler_G_feature = MultiStepLR(optim_G_feature, train_config.epoch_milestones, gamma=0.5, last_epoch=s_epoch - 1)
scheduler_G_warping = MultiStepLR(optim_G_warping, train_config.epoch_milestones, gamma=0.5, last_epoch=s_epoch - 1)
scheduler_G_generator = MultiStepLR(optim_G_generator, train_config.epoch_milestones, gamma=0.5, last_epoch=s_epoch - 1)

scaler = GradScaler("cuda")
for epoch in range(s_epoch, train_config.num_epochs):
    msg = f'Training {epoch} started, current best val_loss is {best_val_loss}.'
    send_email(msg, subject='LivePortrait Stage1 Training Update')
    print(f'\n-EPOCH {epoch}: Training started, {train_config.num_epochs} in total. [{cur_time()}]')

    # A) 训练过程 ---------------------------------------------------
    if best_val_loss != float('inf'):
        data_cnt = 0
        ckpt_cnt = 0    #该epoch内, 保存ckpt的次数
        logging_cnt = 0 #该epoch内, 输出logging的次数

        stage1_D.train()
        stage1_G.set_modules_mode('train')
        for x in train_loader:
            if x == None:
                continue

            for opt in (optim_G_motion, optim_G_feature, optim_G_warping, optim_G_generator):
                opt.zero_grad(set_to_none=True)

            with autocast(device_type='cuda', dtype=torch.float16):
                gen_512, G_loss_dict = stage1_G(x)
                loss_terms = []
                for name, val in G_loss_dict.items():
                    if torch.isfinite(val).all():
                        loss_terms.append(val.mean())
                G_loss = sum(loss_terms) if loss_terms else torch.tensor(0.0, device='cuda')
                if not torch.isfinite(G_loss):
                    print(f"-WARRING: G_loss is NaN, still doing backward!!!!!")

            scaler.scale(G_loss).backward()
            for opt in (optim_G_motion, optim_G_feature, optim_G_warping, optim_G_generator):
                scaler.unscale_(opt)
                scaler.step(opt)

            D_loss_dict = {}
            if train_config.loss_dic['gen_global']:
                optim_D_global.zero_grad(set_to_none=True)
                with torch.no_grad():
                    gen_256 = F.interpolate(gen_512, size=(256, 256), mode='bilinear', align_corners=False)
                with autocast(device_type='cuda', dtype=torch.float16):
                    D_loss_dict = stage1_D(x['driving'], gen_256)
                    loss_terms = []
                    for name, val in D_loss_dict.items():
                        if torch.isfinite(val).all():
                            loss_terms.append(val.mean())
                    D_loss = sum(loss_terms) if loss_terms else torch.tensor(0.0, device='cuda')
                    if not torch.isfinite(D_loss):
                        print(f"-WARRING: D_loss is NaN, still doing backward!!!!!")
                scaler.scale(D_loss).backward()
                scaler.unscale_(optim_D_global)
                torch.nn.utils.clip_grad_norm_(stage1_D.disc_global.parameters(), 1.0)     #梯度剪裁
                scaler.step(optim_D_global)
            else:
                D_loss_dict = {}

            scaler.update()

            # 记录损失到loss log文件
            loss_string = f"{epoch}|T|" + '|'.join([f'{key}-{G_loss_dict[key].mean().detach().data.cpu().numpy():.5f}' for key in G_loss_dict]) +'|'+ '|'.join([f'{key}-{D_loss_dict[key].mean().detach().data.cpu().numpy():.5f}' for key in D_loss_dict])
            print(loss_string, file=loss_log_file)
            loss_log_file.flush()

            # 更新用了多少数据训练, 达到一定数据量, 就保存一下ckpt和各个模型
            data_cnt += x['driving'].shape[0]
            if data_cnt >= train_config.logging_train_cnt*(logging_cnt+1):
                logging_cnt += 1
                print(f"-EPOCH {epoch}: currently trained on {data_cnt} data. [{cur_time()}]")
            if data_cnt >= train_config.ckpt_train_cnt*(ckpt_cnt+1):
                ckpt_cnt += 1
                ckpt_dict = {
                    'epoch': epoch,
                    'val_loss': float('inf'),
                    'stage1_D': stage1_D.state_dict(),
                    'stage1_G': stage1_G.state_dict(),
                    'optim_D_global': optim_D_global.state_dict(),
                    'optim_G_motion': optim_G_motion.state_dict(),
                    'optim_G_feature': optim_G_feature.state_dict(),
                    'optim_G_warping': optim_G_warping.state_dict(),
                    'optim_G_generator': optim_G_generator.state_dict(),
                }
                _save_checkpoint(train_ckpt_dir, ckpt_dict)
                print(f'-EPOCH {epoch}: Temp checkpoint saved after {data_cnt}. [{cur_time()}]')

                # 保存一张图像(用来检查训练效果)
                img_path = os.path.join(img_ckpt_dir, f'gen_512_{epoch}_{data_cnt}.png')
                plt.imsave(img_path, gen_512[0].permute(1,2,0).detach().cpu().numpy())

            # 如果指定了max_train_cnt的话, 可以提前结束train过程
            if (train_config.max_train_cnt > 0) and (data_cnt >= train_config.max_train_cnt):
                print(f"-EPOCH {epoch}: Training finished early with {data_cnt} data. [{cur_time()}]")
                break

        # 学习率衰减
        for scheduler in (scheduler_D_global, scheduler_G_motion, scheduler_G_feature, scheduler_G_warping, scheduler_G_generator):
            scheduler.step()

    # 保存训练后的模型 (名字 ckpt_{epoch}.pth.tar, 这时还没有val_loss)
    ckpt_dict = {
        'epoch': epoch,
        'val_loss': float('inf'),
        'stage1_D': stage1_D.state_dict(),
        'stage1_G': stage1_G.state_dict(),
        'optim_D_global': optim_D_global.state_dict(),
        'optim_G_motion': optim_G_motion.state_dict(),
        'optim_G_feature': optim_G_feature.state_dict(),
        'optim_G_warping': optim_G_warping.state_dict(),
        'optim_G_generator': optim_G_generator.state_dict(),
    }
    _save_checkpoint(train_ckpt_dir, ckpt_dict)
    print(f'-EPOCH {epoch}: Checkpoint after training saved. [{cur_time()}]')


    # B) 验证过程 ---------------------------------------------------
    data_cnt = 0
    logging_cnt = 0 #该epoch内, 输出logging的次数
    total_val_loss = 0
    stage1_G.set_modules_mode('eval')
    with torch.no_grad():
        print(f"\n-EPOCH {epoch}: Evaluation started. [{cur_time()}]")
        for x in test_loader:
            if x == None:
                continue

            with autocast(device_type='cuda', dtype=torch.float16):
                _, G_loss_dict = stage1_G(x)
                G_loss = sum(val.mean() for val in G_loss_dict.values())
            total_val_loss += G_loss * x['driving'].shape[0]

            # 更新用了多少数据训练, 达到一定数据量, 就输出一下
            data_cnt += x['driving'].shape[0]
            if data_cnt >= train_config.logging_train_cnt*(logging_cnt+1):
                logging_cnt += 1
                print(f"-EPOCH {epoch}: currently evaluated on {data_cnt} data. [{cur_time()}]")
            # 记录损失到loss log文件
            loss_string = f"{epoch}|V|" + '|'.join([f'{key}-{G_loss_dict[key].mean().detach().data.cpu().numpy():.5f}' for key in G_loss_dict])
            print(loss_string, file=loss_log_file)
            loss_log_file.flush()

            # 如果指定了max_eval_cnt的话, 可以提前结束eval过程
            if (train_config.max_eval_cnt > 0) and (data_cnt >= train_config.max_eval_cnt):
                print(f"-EPOCH {epoch}: Evaluation finished early with {data_cnt} data. [{cur_time()}]")
                break

        # 计算平均损失
        avg_val_loss = total_val_loss / data_cnt
        print(f"-EPOCH {epoch}: average val_loss on {data_cnt} data is {avg_val_loss}.")

        # 如果平均损失变小, 说明模型更优, 保存模型权重(无需保存optim)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            folder = stage1_G.save_generators(version=f'{epoch}_{best_val_loss:.5f}')
            folder = stage1_D.save_discriminators(version=f'{epoch}_{best_val_loss:.5f}')
            print(f'-SAVE BEST: current {avg_val_loss} is better, save to {folder}.')

    # 保存训练+验证后的模型 (名字 ckpt_{epoch}.pth.tar, 这时还没有val_loss)
    ckpt_dict = {
        'epoch': epoch,
        'val_loss': avg_val_loss,
        'stage1_D': stage1_D.state_dict(),
        'stage1_G': stage1_G.state_dict(),
        'optim_D_global': optim_D_global.state_dict(),
        'optim_G_motion': optim_G_motion.state_dict(),
        'optim_G_feature': optim_G_feature.state_dict(),
        'optim_G_warping': optim_G_warping.state_dict(),
        'optim_G_generator': optim_G_generator.state_dict(),
    }
    _save_checkpoint(train_ckpt_dir, ckpt_dict)
    print(f'-EPOCH {epoch}: Checkpoint after validation saved and updated. [{cur_time()}]')

loss_log_file.close()
msg = f'Training ended.'
send_email(msg, subject='LivePortrait Stage1 Training Update')
