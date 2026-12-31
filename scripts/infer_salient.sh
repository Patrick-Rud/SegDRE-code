TYPE=$1
MODEL_DIR=$2
SPLIT=$3

NAME=${TYPE}_salient

python run_salient.py --data_dir dataset/docred \
--transformer_type bert \
--model_name_or_path bert-base-cased \
--display_name ${NAME} \
--load_path ${MODEL_DIR} \
--test_file ${SPLIT}.json \
--test_batch_size 8 \
--salient_standard "max_relation"
# --num_labels 4 \
# --evi_thresh 0.2 \
# --num_class 97 


