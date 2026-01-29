import os
os.environ["HF_ENDPOINT"]="https://hf-mirror.com"
import torch
import open_clip
from PIL import Image
import pandas as pd
import gc

IMAGE_PATH = ''
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_ZOO = {
    "Baseline (OpenAI)": ("ViT-B-16", "openai"),
    "SigLIP (Google)": ("ViT-B-16-SigLIP", "webli"),
    "EVA-02-CLIP (SOTA Vision)": ("EVA02-L-14", "merged2b_s4b_b131k"),
    "DFN-CLIP (Apple)": ("ViT-H-14-quickgelu", "dfn5b"),
}

def run_latest_ablation():
    print(f"🚀 Running SOTA Ablation on {DEVICE}...")
    results = []

    for name, (arch, ckpt) in MODEL_ZOO.items():
        print(f"Testing {name}...")
        try:
            model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=ckpt)
            tokenizer = open_clip.get_tokenizer(arch)
            model.to(DEVICE).eval()

            image = Image.open(IMAGE_PATH).convert("RGB")
            image_input = preprocess(image).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                image_feat = model.encode_image(image_input)
                image_feat /= image_feat.norm(dim=-1, keepdim=True)

                text_tokens = tokenizer(PROMPTS).to(DEVICE)
                text_feat = model.encode_text(text_tokens)
                text_feat /= text_feat.norm(dim=-1, keepdim=True)

                logits = model(image_input, text_tokens) if "SigLIP" in name else (
                            model.logit_scale.exp() * image_feat @ text_feat.t())

                if isinstance(logits, tuple): logits = logits[0]
                probs = logits.softmax(dim=-1).cpu().numpy()[0]

            results.append({
                "Model": name,
                "Normal Score": f"{probs[0]:.4f}",
                "Tumor Score": f"{probs[1]:.4f}",
                "Result": "Tumor" if probs[1] > 0.5 else "Normal"
            })

            del model, image_input, text_tokens
            torch.cuda.empty_cache()
            gc.collect()

        except Exception as e:
            print(f"⚠️ {name} Failed: {e}")

    df = pd.DataFrame(results)
    print("\n" + df.to_markdown(index=False))

if __name__ == "__main__":
    run_latest_ablation()