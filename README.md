# PLM-Toolkit
A unified toolkit for extracting representations from diverse Protein Language Models (PLMs).

# 1. Protein representation

## 1.1 ESM-C
from: https://github.com/evolutionaryscale/esm

**time and memory for reference**:
5G 18 min 1w5 sequences(lenth 770) in RTX5090

**install**:
```
conda create --name esmc python=3.10
pip install esm
```

**use**
```
python extract_esmc_emb.py --model_name 600m --model_location /path/esmc_600m_2024_12_v0.pth --fasta_file /path/seqs.fasta --output_dir /path/esmc_600m_embs/
```

**model weights**
already in gpu2/3, ask for zmm


## 1.2 SaProt
from: https://github.com/westlake-repl/SaProt.git

**install**:
```
conda create -n SaProt python=3.10
conda activate SaProt
pip install pip==24.0
pip install -r saprot_requirements.txt
```

pipeline: `extract_saprot_emb.py`

**model weights**
already in gpu2/3, ask for zmm

## 1.3 ESM2
from: https://github.com/facebookresearch/esm




# 2. Molecular representation

## 2.1 Molecular Fingerprint
**install**:
```
conda install -c conda-forge rdkit
```
pipeline: `extract_molecular_fingerprint.ipynb`


## 2.2 UniMol
from: https://github.com/deepmodeling/Uni-Mol
