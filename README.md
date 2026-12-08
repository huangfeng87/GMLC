# GMLC
Synergizing Global Mamba and Local Convolution for Point Cloud Detection
<img src="framework.png" width="80%">
# Installation
Please refer to LION for installation.
# Dataset Preparation
Please follow the instructions from OpenPCDet. We adopt the same data generation process.

# Training
bash scripts/dist_train.sh 8 --cfg_file cfgs/waymo_momdels/GMLC_waymo.yaml #waymo models
