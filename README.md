# Towards Interest-Guided Temporal Fatigue Modeling for Recommendation

This repository provides the official implementation of **IGTF** (*Interest-Guided Temporal Fatigue modeling*), along with data preprocessing, training, and evaluation pipelines on the **KuaiRand-27K** dataset.

## Environment Setup

The code has been tested with **Python 3.12** and **TensorFlow 2.16.2**.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```


## Data Preparation


### Build from Raw Data

1. Download the **KuaiRand-27K** dataset from the [official repository](https://kuairand.com/) and prepare the following files:

  - `log_standard_4_08_to_4_21_27k_part1.csv`
  - `log_standard_4_08_to_4_21_27k_part2.csv`
  - `kuairand_video_categories.csv`

2. Run preprocessing and convert the dataset into training shards:

```bash
python build_kuairand27k_pn.py \
  --raw-data-dir /path/to/KuaiRand-27K/data \
  --categories /path/to/kuairand_video_categories.csv \
  --out /path/to/kuairand_27k_pn

TF_USE_LEGACY_KERAS=1 python convert_kuairand_to_shards.py \
  --data_dir /path/to/kuairand_27k_pn \
  --max_seq_length 200 --shard_rows 50000 --workers 4
```


## Training and Evaluation

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh \
  --data-dir /path/to/kuairand_27k_pn \
  --output-dir outputs/igtf
```

- Model checkpoints are saved to `<output-dir>/saved_models/`, and TensorBoard logs are saved to `<output-dir>/saved_summaries/`.
- Upon completion, the script automatically loads the best checkpoint and evaluates it on the test set, reporting **AUC** and
 **GAUC**.

To evaluate an already trained best checkpoint (loaded automatically from `<output-dir>/saved_models/`):

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh \
  --data-dir /path/to/kuairand_27k_pn \
  --output-dir outputs/igtf \
  --only-test
```

Ensure that the model configuration and vocabularies match those used during training. To run on CPU, set `CUDA_VISIBLE_DEVICES=''`.
