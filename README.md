# PLM-Toolkit
A unified toolkit for extracting representations from diverse Protein Language Models (PLMs).

# Protein representation

## ESM-C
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


## SaProt
from: https://github.com/westlake-repl/SaProt.git


## ESM2
from: https://github.com/facebookresearch/esm




# Molecular representation

## Molecular Fingerprint
**install**:
```
conda install -c conda-forge rdkit
```
pipeline: `extract_molecular_fingerprint.ipynb`


## UniMol
from: https://github.com/deepmodeling/Uni-Mol
