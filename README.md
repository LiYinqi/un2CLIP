<div align="center">

<h2>
🔄️ un<sup>2</sup>CLIP: <br>
Improving CLIP's Visual Detail Capturing Ability via Inverting unCLIP
</h2>

<p style="margin-bottom: -15px;">
<a href="https://scholar.google.com/citations?user=yduPuy8AAAAJ&hl=en">Yinqi Li</a><sup>1,2</sup>,
<a href="https://github.com/ZJHTerry18">Jiahe Zhao</a><sup>1,2</sup>,
<a href="https://vipl.ict.ac.cn/people/_hchang/">Hong Chang</a><sup>1,2</sup>,
<a href="https://scholar.google.com/citations?user=VfS4cisAAAAJ&hl=en">Ruibing Hou</a><sup>1</sup>,
<a href="https://vipl.ict.ac.cn/people/_sgshan/">Shiguang Shan</a><sup>1,2</sup>,
<a href="https://vipl.ict.ac.cn/people/_xlchen/">Xilin Chen</a><sup>1,2</sup>
</p>

<p style="margin-bottom: -20px;">
<sup>1</sup><a href="http://english.ict.cas.cn/">Institute of Computing Technology, Chinese Academy of Sciences</a>
</p>

<p style="margin-bottom: -6px;">
<sup>2</sup><a href="https://english.ucas.ac.cn/">University of Chinese Academy of Sciences</a>
</p>

<h4>
<a href="https://arxiv.org/abs/2505.24517">ArXiv</a>
·
<a href="https://huggingface.co/yinqi/un2CLIP">HuggingFace</a>
·
<a href="https://openreview.net/forum?id=kpdFjNitGW">OpenReview</a>
</h4>

</div>

<p align="center" style="margin-bottom: -15px;">
  <a href="">
    <img src="./assets/teaser.png" width="100%">
  </a>
</p>

<p style="margin-bottom: -17px;">
<a href="https://arxiv.org/abs/2204.06125">unCLIP</a> provides an encoding-decoding tool for observing which features are disregarded by CLIP.
</p>

<p>
<strong>Our un<sup>2</sup>CLIP</strong> further leverages this framework to improve CLIP, aiming to recapture the disregarded features.
</p>


## Installation

Clone this repository and create a conda environment with the following commands:

```bash
git clone git@github.com:LiYinqi/un2CLIP.git
cd un2CLIP

conda env create -f environment.yaml
conda activate un2clip
```


## Pretrained Checkpoints

Our models are released on [HuggingFace🤗](https://huggingface.co/yinqi/un2CLIP/tree/main). 

| CLIP Model            | Resolution | MMVP-VLM (Original) | MMVP-VLM (Ours) | Link                                                                                                       |
|:----------------------|:----------:|:-------------------:|:---------------:|:-----------------------------------------------------------------------------------------------------------|
| OpenAI CLIP ViT-L-14  |    224     |        19.3         |      32.6       | [openai_vit_l_14_224.ckpt](https://huggingface.co/yinqi/un2CLIP/resolve/main/openai_vit_l_14_224.ckpt)     |
| OpenAI CLIP ViT-L-14  |    336     |        20.0         |      30.4       | [openai_vit_l_14_336.ckpt](https://huggingface.co/yinqi/un2CLIP/resolve/main/openai_vit_l_14_336.ckpt)     |
| OpenCLIP ViT-H-14     |    224     |        28.9         |      36.3       | [openclip_vit_h_14_224.ckpt](https://huggingface.co/yinqi/un2CLIP/resolve/main/openclip_vit_h_14_224.ckpt) |
| SigLIP ViT-SO-14      |    384     |        37.0         |      41.5       | [siglip_vit_so_14_384.ckpt](https://huggingface.co/yinqi/un2CLIP/resolve/main/siglip_vit_so_14_384.ckpt)   |

We assume the checkpoints are saved in the `./pretrained_models` directory with their original names.   


## MMVP-VLM Evaluation

1. Download the [MMVP-VLM benchmark](https://huggingface.co/datasets/MMVP/MMVP_VLM) and place it in a local directory.

2. Run the evaluation script for each CLIP model by specifying different `un2clip_ckpt_path` arguments. For example, to evaluate OpenAI CLIP ViT-L-14 at 224 resolution, run:

```bash
python eval_mmvpvlm.py \
  --benchmark_dir "YOUR_MMVP_VLM_PATH" \
  --un2clip_ckpt_path "./pretrained_models/openai_vit_l_14_224.ckpt"
```


## Training

### Preparation

#### (1) Pretrained unCLIP models

Download the pretrained unCLIP models from the [Stable unCLIP huggingface page](https://huggingface.co/stabilityai/stable-diffusion-2-1-unclip) and place them in a local directory, e.g., `./unclip_ckpts`.

> **Note**: Currently, the above official checkpoints as well as corresponding github repos are no longer publicly available (see [discussion](https://www.reddit.com/r/StableDiffusion/comments/1oxz1hs/stable_diffusion_21_demo_has_been_deleted_from/)).
> You may need to find alternative sources to obtain them if not downloaded previously.
> You could also view the original official link via the Wayback Machine.

Additionally, download a `ViT-L-14_stats.th` file using the script below.
This file is required for running the "OpenAI CLIP ViT-L-14" experiments due to its usage in the original Stable unCLIP model.

```bash
# Source: https://github.com/Stability-AI/stablediffusion/blob/main/doc/UNCLIP.MD
mkdir ./unclip_ckpts/karlo_models && cd ./unclip_ckpts/karlo_models
wget https://arena.kakaocdn.net/brainrepo/models/karlo-public/v1.0.0.alpha/0b62380a75e56f073e2844ab5199153d/ViT-L-14_stats.th
cd ../..
```

#### (2) Training dataset

Download the CC3M dataset following the instructions from [image2dataset](https://github.com/rom1504/img2dataset/blob/main/dataset_examples/cc3m.md) 
or from [pixparse/cc3m-wds (community-maintained)](https://huggingface.co/datasets/pixparse/cc3m-wds).

The desired structure is as follows:
```
dataset/
└── CC3M/
    ├── train/
    │   └── images/
    │       ├── 000000000.jpg
    │       ├── 000000001.jpg
    │       └── ...
    └── val/
        └── images/
            ├── 00000000.jpg
            ├── 00000002.jpg
            └── ...
```

### Run

Training can be started with the following example command:

```bash
python main.py \
  --gpus=0,1,2,3,4,5,6,7 \
  --base="$CONFIG" \
  --allow_tf32 \
  --allow_bf16
```

- Configs are provided in the [`./configs/`](./configs/) directory.

- By default, we use TF32 (`--allow_tf32`) and BF16 (`--allow_bf16`) to speed up the training process on NVIDIA Ampere+ GPUs. 
You may disable them if your hardware does not support these features.


## Acknowledgments

This project is built upon the [Stable unCLIP project](https://github.com/Stability-AI/stablediffusion/blob/main/doc/UNCLIP.MD) under the [Stable Diffusion Version 2 repo](https://github.com/Stability-AI/stablediffusion).

Parts of the code from the original [Stable Diffusion repo](https://github.com/CompVis/stable-diffusion) are also referenced in building the training pipeline.

We thank the authors for their excellent work and for open-sourcing the code and models.


## Citation

If you find this code or project useful, please consider giving a star⭐ or citing:  

```bibtex
@inproceedings{li2025un2clip,
  title     = {{un$^2$CLIP}: Improving {CLIP}'s Visual Detail Capturing Ability via Inverting {unCLIP}},
  author    = {Yinqi Li and Jiahe Zhao and Hong Chang and Ruibing Hou and Shiguang Shan and Xilin Chen},
  year      = {2025},
  booktitle = {The Thirty-ninth Annual Conference on Neural Information Processing Systems}
}
```