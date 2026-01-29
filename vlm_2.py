import argparse
import ast
import contextlib
import json
import logging
import os
import random
import sys

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from torchvision import datasets
from tqdm import tqdm

log_format = "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"
logging.basicConfig(level=logging.INFO, format=log_format)
logger = logging.getLogger("main")

openai_templates = [
    lambda c: f"a bad photo of a {c}.",
    lambda c: f"a photo of many {c}.",
    lambda c: f"a sculpture of a {c}.",
    lambda c: f"a photo of the hard to see {c}.",
    lambda c: f"a low resolution photo of the {c}.",
    lambda c: f"a rendering of a {c}.",
    lambda c: f"graffiti of a {c}.",
    lambda c: f"a bad photo of the {c}.",
    lambda c: f"a cropped photo of the {c}.",
    lambda c: f"a tattoo of a {c}.",
    lambda c: f"the embroidered {c}.",
    lambda c: f"a photo of a hard to see {c}.",
    lambda c: f"a bright photo of a {c}.",
    lambda c: f"a photo of a clean {c}.",
    lambda c: f"a photo of a dirty {c}.",
    lambda c: f"a dark photo of the {c}.",
    lambda c: f"a drawing of a {c}.",
    lambda c: f"a photo of my {c}.",
    lambda c: f"the plastic {c}.",
    lambda c: f"a photo of the cool {c}.",
    lambda c: f"a close-up photo of a {c}.",
    lambda c: f"a black and white photo of the {c}.",
    lambda c: f"a painting of the {c}.",
    lambda c: f"a painting of a {c}.",
    lambda c: f"a pixelated photo of the {c}.",
    lambda c: f"a sculpture of the {c}.",
    lambda c: f"a bright photo of the {c}.",
    lambda c: f"a cropped photo of a {c}.",
    lambda c: f"a plastic {c}.",
    lambda c: f"a photo of the dirty {c}.",
    lambda c: f"a jpeg corrupted photo of a {c}.",
    lambda c: f"a blurry photo of the {c}.",
    lambda c: f"a photo of the {c}.",
    lambda c: f"a good photo of the {c}.",
    lambda c: f"a rendering of the {c}.",
    lambda c: f"a {c} in a video game.",
    lambda c: f"a photo of one {c}.",
    lambda c: f"a doodle of a {c}.",
    lambda c: f"a close-up photo of the {c}.",
    lambda c: f"a photo of a {c}.",
    lambda c: f"the origami {c}.",
    lambda c: f"the {c} in a video game.",
    lambda c: f"a sketch of a {c}.",
    lambda c: f"a doodle of the {c}.",
    lambda c: f"a origami {c}.",
    lambda c: f"a low resolution photo of a {c}.",
    lambda c: f"the toy {c}.",
    lambda c: f"a rendition of the {c}.",
    lambda c: f"a photo of the clean {c}.",
    lambda c: f"a photo of a large {c}.",
    lambda c: f"a rendition of a {c}.",
    lambda c: f"a photo of a nice {c}.",
    lambda c: f"a photo of a weird {c}.",
    lambda c: f"a blurry photo of a {c}.",
    lambda c: f"a cartoon {c}.",
    lambda c: f"art of a {c}.",
    lambda c: f"a sketch of the {c}.",
    lambda c: f"a embroidered {c}.",
    lambda c: f"a pixelated photo of a {c}.",
    lambda c: f"itap of the {c}.",
    lambda c: f"a jpeg corrupted photo of the {c}.",
    lambda c: f"a good photo of a {c}.",
    lambda c: f"a plushie {c}.",
    lambda c: f"a photo of the nice {c}.",
    lambda c: f"a photo of the small {c}.",
    lambda c: f"a photo of the weird {c}.",
    lambda c: f"the cartoon {c}.",
    lambda c: f"art of the {c}.",
    lambda c: f"a drawing of the {c}.",
    lambda c: f"a photo of the large {c}.",
    lambda c: f"a black and white photo of a {c}.",
    lambda c: f"the plushie {c}.",
    lambda c: f"a dark photo of a {c}.",
    lambda c: f"itap of a {c}.",
    lambda c: f"graffiti of the {c}.",
    lambda c: f"a toy {c}.",
    lambda c: f"itap of my {c}.",
    lambda c: f"a photo of a cool {c}.",
    lambda c: f"a photo of a small {c}.",
    lambda c: f"a tattoo of the {c}.",
]

def parse_args(args):
    class ParseKwargs(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            kw = {}
            for value in values:
                key, value = value.split("=")
                try:
                    kw[key] = ast.literal_eval(value)
                except (ValueError, SyntaxError):
                    kw[key] = str(value)
            setattr(namespace, self.dest, kw)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        type=str,
        default=None,
        nargs="+",
        action=ParseKwargs,
    )
    parser.add_argument(
        "--logs", type=str, default="./logs",
    )
    parser.add_argument(
        "--exp", type=str, default="bioclip-zero-shot",
    )
    parser.add_argument(
        "--workers", type=int, default=0,
    )
    parser.add_argument(
        "--batch-size", type=int, default=64,
    )
    parser.add_argument(
        "--precision",
        choices=["amp", "amp_bf16", "amp_bfloat16", "bf16", "fp32"],
        default="amp",
    )
    parser.add_argument("--seed", type=int, default=0,)
    args = parser.parse_args(args)
    os.makedirs(os.path.join(args.logs, args.exp), exist_ok=True)

    return args

def make_txt_features(model, classnames, templates, args):
    tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip")
    with torch.no_grad():
        txt_features = []
        for classname in tqdm(classnames):
            classname = " ".join(word for word in classname.split("_") if word)
            texts = [template(classname) for template in templates]
            texts = tokenizer(texts).to(args.device)
            class_embeddings = model.encode_text(texts)
            class_embedding = F.normalize(class_embeddings, dim=-1).mean(dim=0)
            class_embedding /= class_embedding.norm()
            txt_features.append(class_embedding)
        txt_features = torch.stack(txt_features, dim=1).to(args.device)
    return txt_features

def accuracy(output, target, topk=(1,)):
    pred = output.topk(max(topk), 1, True, True)[1].t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    return [correct[:k].reshape(-1).float().sum(0, keepdim=True).item() for k in topk]

def get_autocast(precision):
    if precision == "amp":
        return torch.cuda.amp.autocast
    elif precision == "amp_bfloat16" or precision == "amp_bf16":
        return lambda: torch.cuda.amp.autocast(dtype=torch.bfloat16)
    else:
        return contextlib.suppress

def run(model, txt_features, dataloader, args):
    autocast = get_autocast(args.precision)
    cast_dtype = open_clip.get_cast_dtype(args.precision)

    top1, top5, n = 0.0, 0.0, 0.0

    with torch.no_grad():
        for images, targets in tqdm(dataloader, unit_scale=args.batch_size):
            images = images.to(args.device)
            if cast_dtype is not None:
                images = images.to(dtype=cast_dtype)
            targets = targets.to(args.device)

            with autocast():
                image_features = model.encode_image(images)
                image_features = F.normalize(image_features, dim=-1)
                logits = model.logit_scale.exp() * image_features @ txt_features

            acc1, acc5 = accuracy(logits, targets, topk=(1, 5))
            top1 += acc1
            top5 += acc5
            n += images.size(0)

    top1 = top1 / n
    top5 = top5 / n
    return top1, top5

def evaluate(model, data, args):
    results = {}

    logger.info("Starting zero-shot classification.")

    for split in data:
        logger.info("Building zero-shot %s classifier.", split)

        classnames = data[split].dataset.classes
        classnames = [name.replace("_", " ") for name in classnames]

        txt_features = make_txt_features(model, classnames, openai_templates, args)

        logger.info("Got text features.")
        top1, top5 = run(model, txt_features, data[split], args)

        logger.info("%s-top1: %.3f", split, top1 * 100)
        logger.info("%s-top5: %.3f", split, top5 * 100)

        results[f"{split}-top1"] = top1 * 100
        results[f"{split}-top5"] = top5 * 100

        logger.info("Finished zero-shot %s.", split)

    logger.info("Finished zero-shot classification.")

    return results

if __name__ == "__main__":
    args = parse_args(sys.argv[1:])

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

    if torch.cuda.is_available():
        device = "cuda:0"
        torch.cuda.set_device(device)
    else:
        device = "cpu"
    args.device = device

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
        "hf-hub:imageomics/bioclip"
    )

    params_file = os.path.join(args.logs, args.exp, "params.json")
    with open(params_file, "w") as fd:
        params = {name: getattr(args, name) for name in vars(args)}
        json.dump(params, fd, sort_keys=True, indent=4)

    data = {}
    for split, path in args.datasets.items():
        data[split] = torch.utils.data.DataLoader(
            datasets.ImageFolder(path, transform=preprocess_val),
            batch_size=args.batch_size,
            num_workers=args.workers,
            sampler=None,
            shuffle=False,
        )

    model.eval()
    results = evaluate(model, data, args)

    results_file = os.path.join(args.logs, args.exp, "results.json")
    with open(results_file, "w") as fd:
        json.dump(results, fd, indent=4, sort_keys=True)

class ForceNonStrict:
    def __enter__(self):
        self.original_load = torch.nn.Module.load_state_dict

        def non_strict_load(module_self, state_dict, strict=True):
            return self.original_load(module_self, state_dict, strict=False)

        torch.nn.Module.load_state_dict = non_strict_load
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        torch.nn.Module.load_state_dict = self.original_load

def prepare_model(model_key, device='cuda'):
    if model_key not in MODEL_ZOO:
        raise ValueError(f"Model {model_key} not found in MODEL_ZOO")

    arch, ckpt = MODEL_ZOO[model_key]
    print(f"🔄 Loading Model: {model_key} ({arch})...")

    try:
        if "dfn" in model_key or 'eva' in model_key or 'bioclip' in model_key :
            model, preprocess = open_clip.create_model_from_pretrained(arch)
        elif "biomed" in model_key:
            print("   -> 💉 Applying strict=False patch for BiomedCLIP...")
            with ForceNonStrict():
                model, _, preprocess = open_clip.create_model_and_transforms(arch)
        else:
            model, _, preprocess = open_clip.create_model_from_pretrained(arch)

        tokenizer = open_clip.get_tokenizer(ckpt)
        model.to(device).eval()
        return model, preprocess, tokenizer

    except Exception as e:
        print(f"❌ Error loading model {model_key}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def cal_acc(y_pred, y_true, num_classes=2):
    test_accuracy = metrics.accuracy_score(y_true, y_pred)
    f1_macro = metrics.f1_score(y_true, y_pred, average='macro', zero_division=0)
    print("=" * 50)
    print(f"Overall Metrics: Acc: {test_accuracy:.4f}, F1: {f1_macro:.4f}")

    class_names = ["No Tumor", "Tumor"]
    for i in range(num_classes):
        if np.sum(y_true == i) == 0: continue
        f1 = metrics.f1_score(y_true, y_pred, average=None, zero_division=0)[i]
        rec = metrics.recall_score(y_true, y_pred, average=None, zero_division=0)[i]
        print(f" {class_names[i]}: Recall: {rec:.4f}, F1: {f1:.4f}")
    print("=" * 50)

def calculate_ap_for_2d_scores(y_true, y_scores):
    if isinstance(y_scores, list) and len(y_scores) > 0 and isinstance(y_scores[0], torch.Tensor):
        y_scores = torch.stack(y_scores).cpu().detach().numpy()
    elif isinstance(y_scores, torch.Tensor):
        y_scores = y_scores.cpu().detach().numpy()
    else:
        y_scores = np.array(y_scores)

    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().detach().numpy()
    else:
        y_true = np.array(y_true)

    if y_scores.ndim != 2 or y_scores.shape[1] < 2:
        print("[Error] y_scores 必须是二维格式且至少包含两列！")
        return

    positive_scores = y_scores[:, 1]

    try:
        ap = average_precision_score(y_true, positive_scores)
        auc = roc_auc_score(y_true, positive_scores)

        print(f"平均精度 (AP): {ap:.4f}")
        print(f"ROC面积 (AUC): {auc:.4f}")

    except ValueError as e:
        print(f"[Warning] 指标计算失败 (可能是因为测试集中只包含一种类别): {str(e)}")
    except Exception as e:
        print(f"[Warning] 指标计算未知错误: {str(e)}")

def process_batch_images(image_batch, preprocess, device):
    if isinstance(image_batch, torch.Tensor):
        return image_batch.to(device)

    if isinstance(image_batch, (list, tuple)):
        processed = []
        for img in image_batch:
            if isinstance(img, torch.Tensor):
                img = img.cpu()

            try:
                processed.append(preprocess(img))
            except:
                processed.append(img)

        return torch.stack(processed).to(device)

    return image_batch.to(device)