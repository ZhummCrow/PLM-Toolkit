from model.saprot.base import SaprotBaseModel
from transformers import EsmTokenizer
from foldseek_util import get_struc_seq
from tqdm import tqdm
import pandas as pd
import os
from transformers import EsmTokenizer, EsmForMaskedLM
import torch

def Saprot_combine_seq(residue_seq,struc_seq):
    assert len(residue_seq)==len(struc_seq),f'error, residue seq mismath struc seq {len(residue_seq)} {len(struc_seq)}'
    return "".join([aa.upper()+struc_aa.lower() for aa,struc_aa in zip(residue_seq,struc_seq)])

# ==========================================
# 1. parm
# ==========================================
device = "cuda"
model_config = {
    "task": "base",
    "config_path": "/path_to_SaProtWeight/SaProt_650M_AF2", # Note this is the directory path of SaProt, not the ".pt" file
    "load_pretrained": True,
}
foldseek_path = "/path/foldseek"
save_emb_path = "./path_to_emb_path/"
os.makedirs(save_emb_path,exist_ok=True)


# prot_name为最终保存emb的name，'prot_name.tensor'
seq_data = [('prot_nameA','ABCAAWPL','/path_to_struc/struc.pdb'),
            ('prot_nameB','AAAAAAA','/path_to_struc/struc.pdb'),]


# ==========================================
# 2. load model weight
# ==========================================
model = SaprotBaseModel(**model_config)
tokenizer = EsmTokenizer.from_pretrained(model_config["config_path"])
model.to(device)


# ==========================================
# 3. 提取emb示例（每个蛋白一个结构，后面有每个蛋白相同结构的优化版本）
# ==========================================
seq_input = []
foldseek_seq_dict={}
for uid,aa_seq,struc_path in seq_data:
    if struc_path not in foldseek_seq_dict:
        _, foldseek_seq, combined_seq = get_struc_seq(foldseek_path,struc_path, ["A"], plddt_mask=False)["A"]
        foldseek_seq_dict[struc_path]=foldseek_seq
    seq_input.append((uid,Saprot_combine_seq(aa_seq,foldseek_seq_dict[struc_path])))
    
for uid,seq in tqdm(seq_input):
    inputs = tokenizer([seq], return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}    
    embeddings = model.get_hidden_states(inputs, reduction="per_tok")
    torch.save(embeddings[0].detach().cpu(),f"{save_emb_path}/{uid}.tensor")
