# One Head, Three Regimes

**Stress-Testing Anti-Collapse Interfaces in Self-Supervised Learning**

Tianjian Zhou, Yishan Li, Jie Jiang, Yifei Zhang · KDD 2027 Research Track

This repository contains the PyTorch implementation of six self-supervised objectives (SimCLR, MoCo v2, BYOL, SimSiam, VICReg, Barlow Twins), the five projection heads compared in the paper, and the frozen-encoder evaluations.

<p align="center">
  <img src="assets/overview.png" width="90%" alt="Configured-interface audit overview">
</p>

## Setup

1. Create a Python 3.10 environment and install PyTorch and torchvision for your hardware.
2. Clone this repository and install the requirements:

```bash
git clone https://github.com/Jaywalk18/OneHeadThreeRegimes.git
cd OneHeadThreeRegimes
pip install -r requirements.txt
```

3. Place ImageNet-100 under `data/in100/train/<class>/` and `data/in100/val/<class>/`. The class list is in `evaluation/in100_classes.json`.

Datasets and checkpoints are not included.

## Run

Pretrain an encoder with one objective and head, then fit the frozen linear probe:

```bash
python src/vicreg_cifar.py --head tanh --seed 0 --data-root data/in100 --out-dir runs/vicreg_tanh_s0
python src/linear_probe.py --ckpt runs/vicreg_tanh_s0/encoder_final.pt --data-root data/in100
```

Each objective has its own trainer, `src/<objective>_cifar.py`, and `--head` selects `mlp`, `eml`, `signed_power`, `tanh` or `beml`. The default arguments reproduce the core ImageNet-100 setting of the paper. The controlled experiments use the same trainers with options such as `--aug`, `--power`, `--backbone`, `--gamma`, `--clip-grad`, `--latent-predict` and `--momentum-tau`; `python src/<trainer>.py --help` lists them.


Label-budget probes use `src/semisup_probe.py`. Transfer to Food-101, Oxford-IIIT Pets, Flowers-102, DTD and SUN397 uses `evaluation/run_transfer_probe.py`, and ImageNet-C uses `evaluation/run_imagenet_c_eval.py`.

## Analysis

`analysis/` holds the final per-run results of the core grid, the standard-view replications, the mechanism controls and the dose trajectories. The core-grid summary runs on a CPU:

```bash
python analysis/summarize.py
```

## Code layout

- `src/eml.py`: projection heads and the EML photometric transform
- `src/*_cifar.py`: objective-specific trainers, including the DINO boundary check
- `src/linear_probe.py`, `src/semisup_probe.py`: frozen-encoder probes
- `evaluation/`: transfer and ImageNet-C evaluation
- `analysis/`: per-run results and the core-grid summary

Run the CPU checks with `python -m unittest discover -s tests -v`.

## Citation

```bibtex
@inproceedings{zhou2027onehead,
  title     = {One Head, Three Regimes: Stress-Testing Anti-Collapse Interfaces in Self-Supervised Learning},
  author    = {Zhou, Tianjian and Li, Yishan and Jiang, Jie and Zhang, Yifei},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year      = {2027},
  doi       = {10.1145/3862868.3871219}
}
```

The paper will be linked here when the proceedings version is available.

## License

[MIT](LICENSE)
