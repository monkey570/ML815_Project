#!/bin/bash
set -ex

# ------ Change the following to your settings ------

## Set the working directory
workdir=/home/kadri.mufti/lab6/empty

## Set the master and worker nodes (modify to your own nodes you allocated)
# NOTE: THE TRAINING ONLY WORKS ON ws-l4-xxx (except ws-l4-001) and ws-l6-xxx NODES
master_node=ws-l4-001
worker_node=ws-l6-002

# ------ End of changeable variables ------


BASE_PATH=$workdir/gpt
DATA_PATH=$BASE_PATH/my-gpt2_text_document
DS_CONFIG=$workdir/ds_config.json
HOST_FILE=$workdir/hostfile
OUTPUT_DIR=$workdir/output/ds_z${ZERO_STAGE}_nl${NLAYERS}_hs${HIDDEN}_gb${GLOBAL_BATCH}_mb${MICRO_BATCH}

TP=1
PP=1
NLAYERS=12
HIDDEN=512

GLOBAL_BATCH=40
MICRO_BATCH=2

ZERO_STAGE=0
export CUDA_DEVICE_MAX_CONNECTIONS=1

mkdir -p $OUTPUT_DIR

yes | cp -rf /l/users/omar.sayedelahl/Datasets/gpt/ $BASE_PATH

cat <<EOT > $HOST_FILE
${master_node} slots=1
${worker_node} slots=1
EOT

cat <<EOT > $DS_CONFIG
{
  "train_batch_size" : $GLOBAL_BATCH,
  "train_micro_batch_size_per_gpu": $MICRO_BATCH,
  "steps_per_print": 1,

  "zero_optimization": {
    "stage": $ZERO_STAGE,
    "allgather_bucket_size": 5e8,
    "contiguous_gradients": true,
    "reduce_bucket_size": 5e8,
    "stage3_max_live_parameters" : 1e8,
    "stage3_max_reuse_distance" : 1e8,
    "stage3_prefetch_bucket_size" : 1e8,
    "stage3_param_persistence_threshold" : 1e6,
    "sub_group_size": 1e7
  },

  "fp16": {
    "enabled": true,
    "initial_scale_power": 12
  },

  "wall_clock_breakdown" : true
}
EOT

export NCCL_DEBUG=warn 
export MAX_JOBS=10

ds_args=""
ds_args=" --deepspeed ${ds_args}"
ds_args=" --no-pipeline-parallel ${ds_args}" 
ds_args=" --deepspeed_config=$DS_CONFIG ${ds_args}"
ds_args=" --zero-stage=$ZERO_STAGE ${ds_args}"
ds_args=" --deepspeed-activation-checkpointing ${ds_args}"

# if local host is master node: --node-rank 0 is used, otherwise --node-rank 1 is used

if [ "$(hostname)" == $master_node ]; then  # if master node is this node, set node-rank to 0
    deepspeed --num_gpus 1 --num_nodes 2 --hostfile $HOST_FILE --no_ssh --node_rank=0 --master_addr $master_node --master_port=12345 pretrain_gpt.py \
    --tensor-model-parallel-size $TP \
    --pipeline-model-parallel-size $PP \
    --num-layers $NLAYERS \
    --hidden-size $HIDDEN \
    --num-attention-heads 8 \
    --seq-length 2048 \
    --loss-scale 12 \
    --max-position-embeddings 2048 \
    --micro-batch-size $MICRO_BATCH \
    --global-batch-size $GLOBAL_BATCH \
    --train-iters 3 \
    --lr 6.0e-5 \
    --min-lr 6.0e-6 \
    --lr-decay-style cosine \
    --log-interval 1 \
    --eval-iters 0 \
    --eval-interval 10000 \
    --data-path $DATA_PATH \
    --vocab-file $BASE_PATH/gpt2-vocab.json \
    --merge-file $BASE_PATH/gpt2-merges.txt \
    --split 98,2,0 \
    --clip-grad 1.0 \
    --weight-decay 0.1 \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --init-method-std 0.006 \
    --fp16 \
    $ds_args \
    --log-interval 1 \
    --checkpoint-activations \
    --use-flash-attn-v2 \
    --timing-log-level 2 \
    --vocab-size 50000
    # --exit-interval 5000 | tee ${OUTPUT_DIR}/output.log
    # --tensorboard-dir $OUTPUT_DIR \

else  # if worker node is this node, set node-rank to 1
    deepspeed --num_gpus 1 --num_nodes 2 --hostfile $HOST_FILE --no_ssh --node_rank=1 --master_addr $master_node --master_port=12345 pretrain_gpt.py \
    --tensor-model-parallel-size $TP \
    --pipeline-model-parallel-size $PP \
    --num-layers $NLAYERS \
    --hidden-size $HIDDEN \
    --num-attention-heads 8 \
    --seq-length 2048 \
    --loss-scale 12 \
    --max-position-embeddings 2048 \
    --micro-batch-size $MICRO_BATCH \
    --global-batch-size $GLOBAL_BATCH \
    --train-iters 3 \
    --lr 6.0e-5 \
    --min-lr 6.0e-6 \
    --lr-decay-style cosine \
    --log-interval 1 \
    --eval-iters 0 \
    --eval-interval 10000 \
    --data-path $DATA_PATH \
    --vocab-file $BASE_PATH/gpt2-vocab.json \
    --merge-file $BASE_PATH/gpt2-merges.txt \
    --split 98,2,0 \
    --clip-grad 1.0 \
    --weight-decay 0.1 \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --init-method-std 0.006 \
    --fp16 \
    $ds_args \
    --log-interval 1 \
    --checkpoint-activations \
    --timing-log-level 2 \
    --vocab-size 50000
    # --exit-interval 5000 | tee ${OUTPUT_DIR}/output.log
    # --tensorboard-dir $OUTPUT_DIR \
fi
