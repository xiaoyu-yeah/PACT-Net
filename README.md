# PACT-Net

> PACT-Net (Prior-guided Adaptive Cross-domain Transfer Network) is designed to transfer EEG emotion knowledge from typically developing (TD) children to children with autism spectrum disorder (ASD) without ASD emotion labels, enabling cross-population EEG emotion recognition.

![PACT-Net architecture](./PACT-Net.png)

## Abstract

Children with autism spectrum disorder (ASD) suffer emotional processing impairments, requiring objective EEG-based assessment for clinical intervention. However, large labeled ASD EEG datasets are hard to collect due to poor child compliance, and cross-group neurophysiological gaps degrade supervised model generalization. This work proposes the Prior-guided Adaptive Cross-domain Transfer Network (PACT-Net) for label-free ASD emotion recognition, transferring affective knowledge from typically developing (TD) children to autistic children. PACT-Net jointly optimizes three core modules: multiband differential entropy extracts frequency EEG cues; a prior-aware learnable graph models adaptive spatial brain connectivity; a local-to-global encoder captures transient temporal neural dynamics. An adversarial domain alignment module maps TD and ASD features into a shared latent space to reduce distribution discrepancy, with crossattention fusion boosting feature discriminability. In the TD-source ASD-target setup, our method reaches 92.53% accuracy and 92.50% F1-score on ASD test data, outperforming state-of-the-art methods by 9.51%. Without any ASD labels, PACT-Net attains comparable performance to supervised models trained on 50% ASD annotations.The results demonstrate that this spatiotemporal transfer framework holds significant potential as a robust and objective tool for clinical ASD emotion screening.The code is available at https://github.com/xiaoyu-yeah/PACT-Net.

## Tech Stack
- Language: Python 3.10+
- Deep Learning: PyTorch, PyTorch Geometric, torch-scatter
- Numerical and Signal Processing: NumPy, SciPy
- Graph and Data Processing: NetworkX, pandas
- Evaluation and Visualization: scikit-learn, Matplotlib, Seaborn
- Acceleration: CUDA

## Environment Requirements
- Python >= 3.10
- PyTorch must match the local CUDA version
- PyTorch Geometric and its dependencies must match the PyTorch version
- ASD/TD data and SEED data need to be prepared separately; raw EEG data is not included in this repository

## Data and Licensing
ASD/TD EEG data involves participant privacy and is not contained in this repository. The SEED Dataset shall be obtained in accordance with its official terms of use: [SEED Dataset](https://bcmi.sjtu.edu.cn/home/seed/). This project does not yet ship with a standalone open-source license. If you intend to release it publicly, add a `LICENSE` file subject to the data licenses and authorization from the code authors.

## Citation
If this project contributes to your research, please cite:


