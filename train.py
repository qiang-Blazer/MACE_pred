import os
import numpy as np
import random
import torch
import argparse
import warnings
warnings.filterwarnings("ignore")
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts, ExponentialLR
from torch.utils.data import DataLoader

from dataloader.dataset import HeartTandTableDataset
from models.model import HeartTTableNet
from utils.utils import set_seed, make_runs_dir, save_args


def negative_log_likelihood(E, risk):
    """
    Define Cox PH partial likelihood function loss.
    Arguments: E (censoring status), risk (risk [log hazard ratio] predicted by network) for batch of input subjects
    As defined, this function requires that all subjects in input batch must be sorted in descending order of
    survival/censoring time (i.e. arguments E and risk will be in this order)
    """
    hazard_ratio = torch.exp(risk)
    log_risk = torch.log(torch.cumsum(hazard_ratio, dim=0))
    uncensored_likelihood = risk - log_risk
    censored_likelihood = uncensored_likelihood * E
    neg_likelihood = -torch.sum(censored_likelihood)
    return neg_likelihood


def train(epoch):
    running_loss = 0.0
    model.train() 
    for heartT, table_con, table_cat, event, time in train_dataloader:
        optimizer.zero_grad()

        event = event.cuda()
        time = time.cuda()
        risk_preds = model(heartT.cuda(), table_con.cuda(), table_cat.cuda())
        sort_idx = torch.argsort(time, descending=True, dim=0)
        event = event[sort_idx]
        risk_preds = risk_preds[sort_idx]
        loss = negative_log_likelihood(event, risk_preds)
        running_loss += loss.item()

        loss.backward()        
        optimizer.step()
    scheduler.step()
 
    log = f'Epoch: {epoch:03d}, [Train] Loss: {running_loss/len(train_dataloader):.4f}' 
    print(log)
    global training_logs
    training_logs += log+"\n"


def val(epoch):
    running_loss = 0.0
    model.eval() 
    with torch.no_grad():
        for heartT, table_con, table_cat, event, time in val_dataloader:
            event = event.cuda()
            time = time.cuda()
            risk_preds = model(heartT.cuda(), table_con.cuda(), table_cat.cuda())
            sort_idx = torch.argsort(time, descending=True, dim=0)
            event = event[sort_idx]
            time = time[sort_idx]
            loss = negative_log_likelihood(event, risk_preds)
            running_loss += loss.item()

    val_loss = running_loss/len(val_dataloader)
    log = f'Epoch: {epoch:03d}, [Val] Loss: {val_loss:.4f}'  
    print(log)
    global training_logs
    training_logs += log+"\n"

    return val_loss


if __name__ == '__main__':
    # ==============================
    # Parse Arguments
    # ==============================
    parser = argparse.ArgumentParser()
    parser.add_argument('--cuda_id', type=str, default='3', help='Cuda id to use')
    parser.add_argument('--epoch', type=int, default=50, help='Number of epochs') 
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--lr', type=float, default=0.0001, help='learning rate')
    parser.add_argument('--scheduler', type=str, default="ExponentialLR", help='Scheduler used in training')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers for dataloader')
    parser.add_argument('--batch_size', type=int, default=8, help='batch size')
    parser.add_argument('--embedding_dim', type=int, default=128, help='embedding dimension')
    parser.add_argument('--frame-num', type=int, default=30, help='number of frames')
    parser.add_argument('--volume_shape', type=list, default=[64,64,64], help='shape of the input volume')
    parser.add_argument('--patch_size', type=int, default=16, help='size of the patch')
    parser.add_argument('--pretrained_weights', type=str, default=None, help='Path to pretrained weights')

    args = parser.parse_args()
    set_seed(args.seed)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.cuda_id)
    # Data
    train_dataset = HeartTandTableDataset(volume_shape=args.volume_shape, seed=args.seed, train=True)
    val_dataset = HeartTandTableDataset(volume_shape=args.volume_shape, seed=args.seed, train=False)
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False, num_workers=args.num_workers, pin_memory=True)
    val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=args.num_workers, pin_memory=True)
    # Model
    model = HeartTTableNet(C=args.embedding_dim, T=args.frame_num, 
                           D=args.volume_shape[0], H=args.volume_shape[1], W=args.volume_shape[2], patch_size=args.patch_size)
    if args.pretrained_weights is not None:
        model.encoder.load_state_dict(torch.load(args.pretrained_weights))
    model.cuda()

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Scheduler
    if args.scheduler.lower() == "cosineannealinglr":
        scheduler = CosineAnnealingLR(optimizer, T_max=20) #drop to 0 at T_max/3*T_max/5*T_max/7*T_max , restart at 2*T_max/4*T_max/6*T_max/8*T_max 
    elif args.scheduler.lower() == "cosineannealingwarmrestarts":
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2, eta_min=0) #drop to 0 and restart at T_0/T_0+T_mult*T_0/T_0+(T_mult+T_mult**2)*T_0/T_0+(T_mult+T_mult**2+T_mult**3)*T_0
    elif args.scheduler.lower() == "exponentiallr":
        scheduler = ExponentialLR(optimizer, gamma=0.95) #decay by 0.9 at each epoch
    else:
        raise ValueError(f"The argument --scheduler can not be {args.scheduler}")

    #train the model
    training_logs = ""
    print("Start training...")
    result_dir = make_runs_dir('runs','train1')
    min_val_loss = 10000.0
    for epoch in range(1,args.epoch+1):
        train(epoch)           
        val_loss = val(epoch)
        if val_loss < min_val_loss:
            min_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(result_dir, 'model.pth'))

    #make dir to save results 
    save_args(args, result_dir)
    with open(os.path.join(result_dir,'logs.txt'), 'w') as f:
        f.write(training_logs)
        f.close()