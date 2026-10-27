
## LID: Unsupervised Medical Image Classification via Noisy and Dual-Imbalanced Optimization

## ABSTRACT
Unsupervised medical image classification reduces annotation costs, but reliable supervision remains challenging. VLMs offer a zero-shot alternative yet fail on a dual imbalance: global representations are dominated by normal tissue/background, weakening small-lesion evidence, while long-tailed distributions and pseudo-label noise hinder downstream learning. We propose Long-tailed Imbalance Denoising (LID), a framework to cast VLM-pseudo-label-supervised unlabeled medical image classification as long-tailed noisy-label learning. During training-free pseudo-label generation, Lesion-aware Local Evidence Enhancement (LALE) enhances lesion-relevant local evidence that complements the global representation, while Class-wise Patch-level Evidence Mining (CPEM) selectively aggregates evidence from patch predictions and calibrates class scores to improve pseudo-label quality. In Progressive Robust Self-training, Class-Adaptive Dual-End Curriculum Filtering (CDCF) integrates Momentum-Guided Curriculum Filtering (MGCF) and Class-Adaptive Truncation Rate (CATR) to adaptively filter out noisy samples and well-learned easy samples based on class-wise learning states. Gated Structural Consistency Rectification (GSCR) resolves semantic–structural label conflicts using within-class relative confidence, preserving useful supervision. Soft-boundary Generalized Cross-Entropy (SB-GCE) provides instance-adaptive long-tail compensation while suppressing residual noise. Experiments on four medical imaging datasets under varying imbalance ratios show improved classification performance, highlighting LID's potential to reduce annotation requirements.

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





