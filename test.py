# coding:utf-8
import argparse
import sys

from utils2.cls_tools import predict_dataset_train,predict_dataset_test,sigmoid,evaluate_image_level
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import cv2
import imutils
from skimage import io
import torch
from tqdm import tqdm
import logging
import os
from utils2.cls_tools import evaluate_image_level
from utils2.cls_tools import analysis_scores
import numpy as np
from PIL import Image, ImageDraw
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score, precision_recall_curve
from constants import *
from net.Res_18.RN18 import Resnet
import os


device = torch.device('cuda:1')

Image.MAX_IMAGE_PIXELS = None

def get_list(path,data_id):
    X_ori_files = []
    Y = []
    basepath = path
    pathX = basepath + '/image/'
    X_sub_files = os.listdir(pathX)
    X_sub_files.sort()
    if data_id== 'Brain':
        for i in range(len(X_sub_files)):
            X_full_path_file = pathX + X_sub_files[i]
            X_ori_files.append(X_full_path_file)
            if os.path.splitext(X_sub_files[i])[0][-1] == '1':
                Y.append(0.)
            else:
                Y.append(1.)
    elif data_id== 'OCT':
        for i in range(len(X_sub_files)):
            X_full_path_file = pathX + X_sub_files[i]
            X_ori_files.append(X_full_path_file)
            if os.path.splitext(X_sub_files[i])[0][-1] == '0':
                Y.append(0.)
            else:
                Y.append(1.)
    elif data_id== 'MET':
        for i in range(len(X_sub_files)):
            X_full_path_file = pathX + X_sub_files[i]
            X_ori_files.append(X_full_path_file)
            if os.path.splitext(X_sub_files[i])[0][-1] == '1':
                Y.append(0.)
            else:
                Y.append(1.)
    elif data_id== 'RSNA':
        for i in range(len(X_sub_files)):
            X_full_path_file = pathX + X_sub_files[i]
            X_ori_files.append(X_full_path_file)
            if os.path.splitext(X_sub_files[i])[0][-1] == '0':
                Y.append(0.)
            else:
                Y.append(1.)

    return X_ori_files,Y

def keep_image_size_open(img, size=(512, 512)):
    temp = max(img.size)
    mask = Image.new('RGB', (temp, temp), (0, 0, 0))
    mask.paste(img, (0, 0))
    mask = mask.resize(size)
    return mask

def UNetMitosisDetection(path_model):
    if torch.cuda.is_available():
        print("Model loaded on CUDA")
        net1 = Resnet(in_channels=args.input_shape[0], n_classes=1, n_blocks=args.n_blocks, pretrained=args.pretrained,
                      mode=args.mode, aggregation=args.aggregation, backbone=args.backbone).to(device)
        net1 = net1.to(device)
        if os.path.exists(path_model):
            net1.load_state_dict(torch.load(path_model),strict=True)
            net1.eval()
            print('successful load weight！')
        else:
            raise FileNotFoundError(f'Weight file not found: {path_model}. Experiment aborted.')

        logging.info("Model loaded.")
        return net1

def draw_auc_curve(y_true, y_pred_probs):
    fpr, tpr, thresholds_roc = roc_curve(y_true, y_pred_probs)
    auc_score = roc_auc_score(y_true, y_pred_probs)

    ap_score = average_precision_score(y_true, y_pred_probs)
    precision, recall, thresholds_pr = precision_recall_curve(y_true, y_pred_probs)

    print('*' * 20, "METRICS INFO", '*' * 20)
    print(f"AUC-ROC Score: {auc_score:.4f}")
    print(f"Average Precision (AP): {ap_score:.4f}")
    print('*' * 52)

def calculate_classification_metrics(y_true, y_pred):
    TP_cls = 0
    FP_cls = 0
    FN_cls = 0
    TN_cls = 0

    for true, pred in zip(y_true, y_pred):
        if true == 1 and pred == 1:
            TP_cls += 1
        elif true == 0 and pred == 1:
            FP_cls += 1
        elif true == 1 and pred == 0:
            FN_cls += 1
        elif true == 0 and pred == 0:
            TN_cls += 1

    smooth = 1e-5
    precision_cls = TP_cls / (TP_cls + FP_cls + smooth)
    recall_cls = TP_cls / (TP_cls + FN_cls + smooth)
    f1_cls = 2 * (precision_cls * recall_cls) / (precision_cls + recall_cls + smooth)

    sensitivity_cls, specificity_cls, ppv_cls, npv_cls = analysis_scores(TP_cls, TN_cls, FP_cls, FN_cls)
    return {
        "TP_cls": TP_cls,
        "FP_cls": FP_cls,
        "FN_cls": FN_cls,
        "TN_cls": TN_cls,
        "precision_cls": precision_cls,
        "recall_cls": recall_cls,
        "f1_cls": f1_cls,
        "sensitivity_cls": recall_cls,
        "specificity_cls": specificity_cls,
        "ppv_cls": ppv_cls,
        "npv_cls": npv_cls
    }

def predict(X_ori_list, Y_ori_list,pred_save_dir):
    model.eval()

    X_ori_files = X_ori_list

    Y_true = []
    Y_pred = []
    Y_scores = []

    print("Start Prediction...")
    for index in tqdm(range(len(X_ori_files))):
        im = np.array(io.imread(X_ori_files[index]), dtype=np.float32)
        y_true = int(Y_ori_list[index])

        if len(im.shape) == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
        elif im.shape[2] == 1:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
        elif im.shape[2] == 4:
            im = im[:, :, :3]

        im = cv2.resize(im, (args.input_shape[2], args.input_shape[1]))
        im = np.transpose(im, (2, 0, 1)) / 255.0

        input_tensor = torch.tensor(im).float().unsqueeze(0).to(device)

        with torch.no_grad():
            pred_logits, fea, cam_logits,un = model(input_tensor)
            mask_pred = sigmoid(cam_logits.squeeze().cpu().detach().numpy())

            img_basename = os.path.splitext(os.path.basename(X_ori_files[index]))[0]

            score = torch.sigmoid(pred_logits).item()

        Y_scores.append(score)
        Y_true.append(y_true)

        if score > args.thr:
            Y_pred.append(1)
        else:
            Y_pred.append(0)

    Y_true = np.array(Y_true)
    Y_pred = np.array(Y_pred)
    Y_scores = np.array(Y_scores)

    metrics_val,th = evaluate_image_level(Y_true,Y_scores)
    print("\n" + "=" * 60)
    print("验证集所有评估指标")
    print("=" * 60)
    print(f"最优阈值（Optimal Threshold）: {th:.4f}")
    print(f"准确率（Accuracy）: {metrics_val['accuracy']:.4f}")
    print(f"F1分数（F1-Score）: {metrics_val['f1']:.4f}")
    print(f"AUC-ROC分数: {metrics_val['AUC']:.4f}")
    print(f"AP分数: {metrics_val['AP']:.4f}")
    print(f"召回率（Recall）: {metrics_val['rec']:.4f}")
    print(f"精确率（Precision）: {metrics_val['prec']:.4f}")
    print(f"\n混淆矩阵（Confusion Matrix）:")
    print(metrics_val['cm'])
    tn_val, fp_val, fn_val, tp_val = metrics_val['cm'].ravel()
    print(f"真负例（TN）: {tn_val} | 假正例（FP）: {fp_val}")
    print(f"假负例（FN）: {fn_val} | 真正例（TP）: {tp_val}")
    print("=" * 60)

    cls_metrics = calculate_classification_metrics(Y_true, Y_pred)

    print('*'*20,"CLS："'*'*20)
    for key, value in cls_metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    print('*'*20,"CLS："'*'*20)

class Logger(object):
    def __init__(self, filename="Default.log", stream=sys.stdout):
        self.terminal = stream
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Detection')
    parser.add_argument("--n_blocks", default=3, type=int)
    parser.add_argument("--input_shape", default=(3, 512, 512), type=list)
    parser.add_argument("--dataset_id", default='OCT', type=str)
    parser.add_argument('--model_path', type=str,default='',help='Path to the model checkpoint')

    args = parser.parse_args()
    if "Brain" in args.dataset_id:
        dir_dataset = PATH_Brain_Test_IMAGES
    elif "MET" in args.dataset_id:
        dir_dataset = PATH_Met_Test_IMAGES
    elif "RSNA" in args.dataset_id:
        dir_dataset = PATH_RSNA_Test_IMAGES
    elif "OCT" in args.dataset_id:
        dir_dataset = PATH_OCT_Test_IMAGES
    else:
        print('No dataset')
    model_dir = os.path.dirname(args.model_path)
    log_path = os.path.join(model_dir, "test_log.txt")
    sys.stdout = Logger(log_path, sys.stdout)
    sys.stderr = Logger(log_path, sys.stderr)
    print(f"Log will be saved to: {log_path}")

    model = UNetMitosisDetection(args.model_path)
    x_list, Y = get_list(dir_dataset,args.dataset_id)

    pred_save_dir = os.path.join(model_dir, "pred")
    if not os.path.exists(pred_save_dir):
        os.makedirs(pred_save_dir)
        print(f"Created mask save directory: {pred_save_dir}")

    predict(x_list, Y, pred_save_dir)