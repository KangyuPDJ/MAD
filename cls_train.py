import csv
import datetime
import gc
import os
import time
import random
from typing import Union, List
import torch
from torch.utils import data
import segmentation_models_pytorch
from net.Res_18.RN18 import Resnet
import argparse
import json
import torch
import os
import time
import pandas as pd
import numpy as np
from dataset.dataset_cls import Dataset, Generator
from constants import *
from utils2.cls_tools import predict_dataset_train,predict_dataset_test,sigmoid,evaluate_image_level
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

def seed_torch(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def Network(path_model):

    # TODO: The new model architecture
    if torch.cuda.is_available():
        print("Model loaded on CUDA")
        net1 = Resnet(in_channels=args.input_shape[0], n_classes=1, n_blocks=args.n_blocks, pretrained=args.pretrained,
                       mode=args.mode, aggregation=args.aggregation, backbone=args.backbone).to(device)
        if os.path.exists(path_model):
            net1.load_state_dict(torch.load(path_model)['model_state_dict'])
            print('successful load weight！')
        else:
            print('not successful load weight')

        return net1

def main(args):
    # Set train dataset
    model = Network('root/a.pth')

    train_dataset = Dataset(args.dataset_id, partition='train', input_shape=args.input_shape,
                            preallocate=args.preallocate,  dir_images=args.dir_images,csv=args.csv)
    # Set validation and testing datasets
    # val_dataset = Dataset(args.dataset_id, partition='val', input_shape=args.input_shape, labels=1,
    #                       preallocate=args.preallocate, dir_images=args.dir_images, dir_masks=args.dir_masks)
    test_dataset = Dataset(args.dataset_id, partition='test', input_shape=args.input_shape,
                            preallocate=args.preallocate,  dir_images=args.dir_images)

    train_generator = Generator(train_dataset, args.batch_size, shuffle=True, balance=False,
                                strong_augmentation=args.strong_augmentation)

    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, 0)
    Lce = torch.nn.BCEWithLogitsLoss().to(device)
    history, val_acc_min = [], 0
    for i_epoch in range(args.epochs):
        Y_train , Yhat_train = [], []
        loss_ce_over_all, loss_constraint_over_all = 0.0, 0.0
        for i_iteration, (X, Y, P,_) in enumerate(train_generator):
            model.train()
            X = torch.tensor(X).float().to(device)
            Y = torch.tensor(Y).float().to(device)
            P = torch.tensor(P).float().to(device)
            # Apply data augmentation
            # if args.augmentation:
            #     # Forward augmentation
            #     M = torch.tensor(M).float().to(device)
            #     X, M = train_generator.augmentations(X, M)
            #     # Check if the mitosis is still in the image after spatial augmentations
            #     Y = M.contiguous().view((M.shape[0], -1)).max(-1)[-0].detach()  # New mitosis label
            #     # Y = (Y > 0).to(torch.float32)
            #     Y = (Y > 0).to(torch.int64)
            #     M = M.cpu().detach().numpy()  # Recover mask as array
            pred_logits, fea, cam_logits,un_clean = model(X)
            ce = Lce(pred_logits, torch.squeeze(Y))
            L = ce
            L.backward()
            optimizer.step()
            optimizer.zero_grad()
            # Track predictions and losses
            Y_train.append(Y.detach().cpu().numpy())
            Yhat_train.append(torch.sigmoid(pred_logits).detach().cpu().numpy())
            loss_ce_over_all += ce.item()

            # Display losses and acc per iteration
            info = "[INFO] Epoch {}/{}  -- Step {}/{}: Lce={:.4f}".format(
                    i_epoch + 1, args.epochs, i_iteration + 1, len(train_generator), ce.detach().cpu().numpy())
            print(info, end='\r')

    # --- Validation at epoch end
        model.eval()
        # Validation predictions
        Y_val,Yhat_val, Mhat_val = predict_dataset_test(test_dataset, model, bs=8,device=device)
        # Test predictions
        # Y_test, Yhat_test, Mhat_test = predict_dataset(test_dataset, model, bs=8)
        # Train metrics
        metrics_train, _ = evaluate_image_level(np.concatenate(Y_train), np.concatenate(Yhat_train, 0))
        loss_training = loss_ce_over_all / len(train_generator)
        # Validation metrics
        metrics_val, th = evaluate_image_level(Y_val, sigmoid(Yhat_val))
        loss_val = Lce(torch.tensor(Yhat_val).to(device).unsqueeze(-1), torch.tensor(Y_val).to(device)).detach().cpu().numpy()
        # Test metrics


        # Display losses per epoch
        info = "[INFO] Epoch {}/{}  -- Step {}/{}: Lce={:.4f} accuracy={:.4f} ; f1={:.4f} || Lce_val={:.4f} accuracy_val={:.4f} ; f1={:.4f}".format(
            i_epoch + 1, args.epochs, len(train_generator), len(train_generator), loss_training, metrics_train["accuracy"], metrics_train["f1"],
            loss_val, metrics_val["accuracy"], metrics_val["f1"])
        if args.location_constraint:
            loss_constraint_training = loss_constraint_over_all / len(train_generator)
            info += " || Lcons={:.4f}".format(loss_constraint_training)
        print(info, end='\n')

        # Track learning curves
        h = [loss_training, loss_val, metrics_train["accuracy"], metrics_train["f1"], metrics_val["accuracy"],
             metrics_val["f1"]]
        h_caption = ['loss_train', 'loss_val', 'metric_train_acc', 'metric_train_f1', 'metric_val_acc',
                     'metric_val_f1']
        if args.location_constraint:
            h.append(loss_constraint_training)
            h_caption.append('loss_centroid')

        # Save learning curves
        history.append(h)
        history_final = pd.DataFrame(history, columns=h_caption)
        history_final.to_excel(PATH_RESULTS + args.experiment_name + '/lc.xlsx')

        # Save model
        if metrics_val["f1"] > val_acc_min:
            print('Validation F1 improved from ' + str(round(val_acc_min, 5)) + ' to ' + str(
                round(metrics_val["f1"], 5)) + '  ... saving model')
            torch.save(model.state_dict(), PATH_RESULTS + args.experiment_name + '/network_weights_best.pth')
            # torch.save(model.cls_feature_encoder.state_dict(), PATH_RESULTS + args.experiment_name + '/enconder.pth')
            val_acc_min = metrics_val["f1"]
        # if i_epoch % 3 == 0:
        #     save_path = os.path.join(PATH_RESULTS, args.experiment_name, f'network_weights_epoch_{i_epoch}.pth')
        #     print(f'epoch {i_epoch} model saved to {save_path}')
        #     torch.save(model.state_dict(), save_path)
        print('Validation cm: ', end='\n')
        print(metrics_val["cm"], end='\n')
        torch.cuda.empty_cache()

    # Save last model
    torch.save(model.state_dict(), PATH_RESULTS + args.experiment_name + '/network_weights_last.pth')

    # Final localization results using the best model
    model.load_state_dict(torch.load(PATH_RESULTS + args.experiment_name + '/network_weights_best.pth'))

    print('Predicting to validate', end='\n')

    # Test predictions
    Y_test, Yhat_test, Mhat_test = predict_dataset_test(test_dataset, model, bs=8,device=device)
    # Test metrics
    metrics_test, th_test = evaluate_image_level(Y_test, sigmoid(Yhat_test))

    # Save input args
    args.threshold_test = float(round(th_test, 2))
    argparse_dict = vars(args)
    with open(PATH_RESULTS + args.experiment_name + '/setting.txt', 'w') as f:
        json.dump(argparse_dict, f)



if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    # Directories and partition
    parser.add_argument("--dataset_id", default='OCT', type=str)
    parser.add_argument("--experiment_name", default="", type=str)
    parser.add_argument("--dir_images", default='image', type=str)
    parser.add_argument("--anomaly_ratio", type=float, default=1)
    parser.add_argument("--train_csv_path", default='', type=str)

    parser.add_argument("--epochs", default=20, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--input_shape", default=(3, 512, 512), type=list)
    parser.add_argument("--preallocate", default=True, type=lambda x: (str(x).lower() == 'true'), help="xxx")
    parser.add_argument('--wd', '--weight-decay', default=0.001, type=float, metavar='W', help='weight decay (default: 1e-4)',dest='weight_decay')
    ###cls
    parser.add_argument("--n_blocks", default=3, type=int)
    parser.add_argument("--mode", default='instance', type=str)
    parser.add_argument("--aggregation", default='max', type=str)
    parser.add_argument("--backbone", default="RN18", type=str)
    parser.add_argument("--pretrained", default=True, type=lambda x: (str(x).lower() == 'true'), help="xxx")
    parser.add_argument("--location_constraint", default=False, type=lambda x: (str(x).lower() == 'true'), help="xxx")
    parser.add_argument("--alpha_location", default=0.01, type=float)
    parser.add_argument("--augmentation", default=False, type=lambda x: (str(x).lower() == 'true'), help="xxx")
    parser.add_argument("--strong_augmentation", default=False, type=lambda x: (str(x).lower() == 'true'), help="xxx")

    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    seed_torch(args.seed)
    args.csv = os.path.join(args.train_csv_path, 'results_consensus.csv')
    args.experiment_name = os.path.join(args.dataset_id, str(args.anomaly_ratio), args.experiment_name)

    if not os.path.isdir(PATH_RESULTS + args.experiment_name + '/'):
        os.makedirs(PATH_RESULTS + args.experiment_name + '/')
    main(args)