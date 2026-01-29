
## Redefining Medical Anomaly Detection: A Label-Free Framework for Noisy and Dual-Imbalanced Optimization

## ABSTRACT
Medical Anomaly Detection (MAD) typically relies on unsupervised paradigms that are fragile to feature entanglement and implicit assumptions of noise-free data. While Vision-Language Models (VLMs) offer a promising zero-shot alternative, they overlook the dual imbalance in medical imaging: the scarcity of anomalies and subtle anomalies masked by dominant normal backgrounds. To this end, we propose a novel Label-free Imbalanced Denoising (LID) framework that redefines MAD as a noisy, dual-imbalanced binary optimization problem. First, to counteract VLM-induced background dominance, we introduce Latent Anomaly Decoupling (LAD), which employs an orthogonal projection strategy to amplify subtle anomalous signals, combined with Class-wise Patch-level Evidence Mining (CPEM) to generate robust initial pseudo-labels. Second, to distill reliable supervision from pseudo-labels, we devise Class-Adaptive Noise Rate (CANR) alongside Momentum-Guided Curriculum Filtering (MGCF) with dual-end truncation to dynamically filter noise and redundancy for each class, complemented by Gated Structural Consistency Rectification (GSCR) and Soft-boundary Generalized Cross-Entropy (SB-GCE) for label rectification and long-tailed noise optimization. Experiments on four medical modalities show that our method achieves superior unsupervised performance without manual annotation, highlighting its practicality for real-world diagnostics.

#### Hardware

* 128GB of RAM
* 1*Nvidia 5080 16G GPU

## Updates / TODOs
The complete code will be uploaded after it is accepted.
###
#### 1.Preparations
* Data Preparation

   * Download training challenge 1.[Brain MRI](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset/versions/1?resource=download)
2.[RSNA](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/data)  3.[OCT](https://pan.baidu.com/share/init?surl=72rKu7_T5PDZ5ZyHCAxGdg) cgld

#### Contact
If you have any question, please contact whd@guet.edu.cn.





