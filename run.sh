#!/bin/bash

# Begin configuration section.
steps="1-100"

foo=bar

zipformer_jit_model=/gpfs/mariana/home/tanel.alumae/devel/icefall-et-v1/zipformer/exp/offline_sepisup_with_gigaspeech/2a.large/jit_script.pt


export WANDB_PROJECT=simple_speech_llm
export TOKENIZERS_PARALLELISM=false

### Don't change this below ####
. ./parse_options.sh


steps=$(echo $steps | perl -e '$steps=<STDIN>;  $has_format = 0;
  if($steps =~ m:(\d+)\-$:g){$start = $1; $end = $start + 10; $has_format ++;}
        elsif($steps =~ m:(\d+)\-(\d+):g) { $start = $1; $end = $2; if($start == $end){}elsif($start < $end){ $end = $2 +1;}else{die;} $has_format ++; }  
      if($has_format > 0){$steps=$start;  for($i=$start+1; $i < $end; $i++){$steps .=":$i"; }} print $steps;' 2>/dev/null) || exit 1

if [ ! -z "$steps" ]; then
  for x in $(echo $steps | sed 's/[,:]/ /g'); do
    index=$(printf "%02d" $x)
    declare step$index=1
  done
fi

set -e # exit on error

### Don't change until here below ####





if [ ! -z $step03 ]; then
    num_gpus=1


    base_model="meta-llama/Llama-3.2-1B-Instruct"
    projector_type="linear"
    llm_train_mode="none"

    srun -p short --gres gpu:$num_gpus -t 4:00:00 --mem 128G --pty --cpus-per-task=8 \
    torchrun \
          --rdzv-backend=c10d \
          --rdzv-endpoint=localhost:0 \
          --nnodes=1 \
          --nproc-per-node=$num_gpus  \
    train_speech_llm.py \
        --model_name_or_path ${base_model} \
        --zipformer_encoder_path $zipformer_jit_model \
        --train_wav_scp dump/flac.ark/et/train.tr_30sec/wav.scp \
        --eval_wav_scp dump/flac.ark/et/train.dev_30sec/wav.scp \
        --train_text data/et/train.tr_30sec/text.et \
        --eval_text data/et/train.dev_30sec/text.et \
        --output_dir exp/output/${base_model}.${projector_type}.${llm_train_mode}.a \
        --num_train_epochs 2 \
        --llm_train_mode ${llm_train_mode} \
        --per_device_train_batch_size 8 \
        --per_device_eval_batch_size 8 \
        --gradient_accumulation_steps 4 \
        --gradient_checkpointing False \
        --logging_steps="10" \
        --learning_rate 1e-4 \
        --max_grad_norm 1.0 \
        --warmup_steps="100" \
        --finetune_start_step="500" \
        --bf16 True \
        --dataloader_num_workers 8 \
        --start_of_speech_token '<|reserved_special_token_0|>' \
        --end_of_speech_token '<|reserved_special_token_1|>' \
        --do_eval True \
        --eval_strategy="steps" \
        --eval_steps="500" \
        --save_strategy="steps" \
        --save_total_limit=1 \
        --save_steps="500"  \
        --projector_type ${projector_type} \
        --do_eval True \
        --llm_train_mode lora \
        --metric_for_best_model="eval_loss" \
        --greater_is_better=False  

fi


