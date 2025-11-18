import os
import re
import numpy as np
import pandas as pd
import random
import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage import rotate, zoom

def augment_4d_consistent(data_4d, max_angle=180, target_shape=[30,45,45], train=True):
    # 1. 预先生成随机参数
    angle = np.random.uniform(-max_angle, max_angle)  # 统一旋转角度
    
    # 2. 初始化输出数组
    augmented = np.zeros((len(data_4d), *target_shape))
    
    # 3. 对所有时间点应用相同变换
    for t in range(len(data_4d)):
        # 旋转(axes=(1,2)表示绕Z轴(短轴平行轴)旋转平面）
        if train:
            rotated = rotate(data_4d[t], angle, axes=(1, 2), reshape=False, mode='constant', order=0)
        else:
            rotated = data_4d[t]
        # 缩放
        zoom_factors = np.array(target_shape) / np.array(data_4d[t].shape)  # 统一缩放因子
        augmented[t] = zoom(rotated, zoom_factors, order=0)

    return augmented


class HeartTandTableDataset(Dataset):
    def __init__(self, root="datasets", volume_shape=[30,45,45], seed=0, train=True):
        self.video_root = os.path.join(root, 'heartT')
        pos_dirs = [i for i in os.listdir(self.video_root) if i.endswith("1")]
        neg_dirs = [i for i in os.listdir(self.video_root) if i.endswith("0")]
        random.seed(seed)
        random.shuffle(pos_dirs)
        random.shuffle(neg_dirs)
        if train:
            self.video_dirs = pos_dirs[:int(len(pos_dirs)*0.8)] + neg_dirs[:int(len(neg_dirs)*0.8)]
        else:
            self.video_dirs = pos_dirs[int(len(pos_dirs)*0.8):] + neg_dirs[int(len(neg_dirs)*0.8):]
        random.shuffle(self.video_dirs)

        self.train = train
        self.target_shape = volume_shape

        self.df = pd.read_csv(os.path.join(root, 'table.csv'), encoding='utf-8-sig')

    def __len__(self):
        return len(self.video_dirs)

    def __getitem__(self, idx):
        video_dir = self.video_dirs[idx]
        result = self.df[self.df['id'] == int(video_dir.split('_')[0])]  
        video_dir = os.path.join(self.video_root, video_dir)

        heartT = []
        for file in os.listdir(video_dir):
            heart = nib.load(os.path.join(video_dir, file)).get_fdata()[:,:,:].astype(np.int32)
            heartT.append(heart)

        heartT = augment_4d_consistent(heartT, max_angle=180, target_shape=self.target_shape, train=self.train)
        heartT = torch.from_numpy(heartT).float()/3.0

        table = result.iloc[:, 1:46].values.reshape(-1)
        table_con = torch.from_numpy(table[:27]).float()
        table_cat = torch.from_numpy(table[27:]).int()

        time = torch.tensor(result.iloc[:, -1].values[0]).float()
        event = torch.tensor(int(video_dir.split('_')[-1]))

        return heartT, table_con, table_cat, event, time


if __name__ == '__main__':
    dataset = HeartTandTableDataset(volume_shape=[30,30,30], seed=0, train=True)
    data_loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)

    print(len(dataset))
    for i in data_loader:
        print(i[0].shape, i[1].shape, i[2].shape, i[3], i[4])