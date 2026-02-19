# MARS-Sep: Multimodal-Aligned Reinforced Sound Separation
<p align="center">
  <!-- 作者行 -->
  <a href="https://github.com/konjak2e8" style="color: inherit; text-decoration: none;">Zihan Zhang</a><sup>1,*</sup>,
  Xize Cheng<sup>1,*</sup>,
  Zhennan Jiang<sup>2,*</sup>,
  Dongjie Fu<sup>1</sup>,
  Jingyuan Chen<sup>1</sup>
  <br>
  Zhou Zhao<sup>1</sup>,
  Tao Jin<sup>1,†</sup>
  <br><br>
  <!-- 机构行 -->
  <sup>1</sup>Zhejiang University &nbsp;&nbsp;&nbsp;
  <sup>2</sup>CASIA
  <br>
  <sup>†</sup>Corresponding author.
  <sup>*</sup>Equal contribution
  <br><br>
  <!-- 会议行 -->ICLR 2026
</p>


<!-- 徽章 (Badges) 部分 -->
<p align="center">
  <a href="https://arxiv.org/abs/2510.10509" style="text-decoration: none;">
    <img src="https://img.shields.io/badge/Paper-arXiv-b31b1b?logo=arxiv&logoColor=white" alt="Paper"/>
  </a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://mars-sep.github.io/" style="text-decoration: none;">
    <img src="https://img.shields.io/badge/Project-Page-blue?logo=googlechrome&logoColor=white" alt="Project Page"/>
  </a>
  <a href="https://huggingface.co/zihan-audio/MARS-sep" style="text-decoration: none;">
    <img src="https://img.shields.io/badge/Hugging_Face-Models_&_Datasets-F8D44E.svg?logo=huggingface" alt="HuggingFace">
  </a>
  &nbsp;&nbsp;&nbsp;
</p>

## 📣 Overview

<p align="center">
  <img src="assets/banner.png" alt="Method Overview Diagram" width="100%">
</p>


## 📦 Data Preparation

### 🎵 MUSIC Dataset  
Please refer to the script under [`dataset/music`](dataset/music).

### 🔊 VGGSound Dataset  
Please refer to the script under [`dataset/vggsound`](dataset/vggsound).

## 🚀 Installation

Clone the repository and set up the environment:

```bash
git clone https://github.com/mars-sep/ImageBind.git
cd Imagebind
pip install .

git clone https://github.com/mars-sep/MARS-Sep.git
cd MARS-Sep/

conda create -n marssep python=3.10
conda activate marssep

pip install -r requirements.txt
```

## 🏃 Training

```bash
python train.py \
    -o exp/vggsound/marssep \
    -c conf/mars.yaml
    -t data/vggsound/train.csv \
    -v data/vggsound/val.csv \
    --batch_size 128 \
    --workers 20 \
    --emb_dim 1024 \
    --train_mode image text audio \
    --is_feature \
    --feature_mode imagebind
```


## 🔬 Evaluate 

Evaluate on MUSIC and VGGSound.
```bash
OMP_NUM_THREADS=1 python evaluate.py -o exp/vggsound/marssep/ -c conf/mars.yaml -l exp/vggsound/marssep/eval_MUSIC_VGGS.txt -t data/MUSIC/solo/test.csv -t2 data/vggsound/test-good-no-music.csv --no-pit --prompt_ens --audio_source ./MUSIC-aq.npy
```

Evaluate on VGGSound-Clean+ and VGGSound. 

```bash
OMP_NUM_THREADS=1 python evaluate.py -o exp/vggsound/marssep/ -c conf/mars.yaml -l exp/vggsound/marssep/eval_VGGS_VGGSN.txt -t data/vggsound/test-good.csv -t2 data/vggsound/test-no-music.csv --no-pit --prompt_ens --audio_source ./VGGSOUND-aq.npy
```

## 🔍 Inference

```bash
OMP_NUM_THREADS=1 python infer3.py -o exp/vggsound/marssep/  -i "demo/audio/hvCj8Dk0Su4.wav" --text_query "playing bagpipes" -f "exp/vggsound/marssep/hvCj8Dk0Su4/playing bagpipes.wav"
```

## 📜 Citation
If you find our work useful for your research, please feel free to cite our paper:
```bibtex
@misc{zhang2025marssepmultimodalalignedreinforcedsound,
      title={MARS-Sep: Multimodal-Aligned Reinforced Sound Separation}, 
      author={Zihan Zhang and Xize Cheng and Zhennan Jiang and Dongjie Fu and Jingyuan Chen and Zhou Zhao and Tao Jin},
      year={2025},
      eprint={2510.10509},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2510.10509}, 
}
```