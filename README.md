# MGK-DTI

Clean training code for MGK-DTI.

## Data

The four dataset zip files are expected at:

```text
../Datasets/
  BindingDB.zip
  Drugbank.zip
  human.zip
  celegans.zip
```

Preprocess them into numpy files:

```bash
python scripts/preprocess.py
```

## Train

```bash
python scripts/train.py --dataset Human
python scripts/train.py --dataset C.elegans
python scripts/train.py --dataset DrugBank
python scripts/train.py --dataset BindingDB
```

Outputs are saved under `outputs/`.

