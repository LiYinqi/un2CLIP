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


## TODO

- [x] Release model checkpoints.
- [ ] Release training codes.


## Citation

If you find this code or project useful, please consider giving a star⭐ or citing:  

```bibtex
@article{li2025un2clip,
  title   = {{un$^2$CLIP}: Improving {CLIP}'s Visual Detail Capturing Ability via Inverting {unCLIP}},
  author  = {Yinqi Li and Jiahe Zhao and Hong Chang and Ruibing Hou and Shiguang Shan and Xilin Chen},
  year    = {2025},
  journal = {arXiv preprint arXiv: 2505.24517}
}
```