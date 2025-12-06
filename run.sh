#!/bin/bash

# --------------------------- run LightGCN --------------------------------
python main.py --model lightgcn --dataset gowalla --task cf --mode train
