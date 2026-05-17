#!/bin/bash
export PYTHONPATH="$PYTHONPATH:/opt/data/workspace/projects/mnist_gan_embedding"
/opt/data/workspace/projects/mnist_gan_embedding/.venv/bin/python /opt/data/workspace/projects/mnist_gan_embedding/validate_wgan.py \
  --gan-checkpoint /opt/data/workspace/tmp/mnist_gan_embedding/models/wgan_gp/generator_epoch_050.pth \
  --embedding-checkpoint /opt/data/workspace/tmp/mnist_gan_embedding/logs/embedding/embedding_net.pth \
  --output-dir /opt/data/workspace/tmp/mnist_gan_embedding
