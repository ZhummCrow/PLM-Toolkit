from esm.models.esmc import ESMC
from esm.sdk.api import ESMProtein
from esm.tokenization import get_esmc_model_tokenizers
import torch
from Bio import SeqIO
import os
from tqdm import tqdm
import argparse
import pathlib

def ESMC_300M_202412(model_path,device: str = "cpu", use_flash_attn: bool = True):
    with torch.device(device):
        model = ESMC(
            d_model=960,
            n_heads=15,
            n_layers=30,
            tokenizer=get_esmc_model_tokenizers(),
            use_flash_attn=use_flash_attn,
        ).eval()
    state_dict = torch.load(
        model_path,
        map_location=device,
    )
    model.load_state_dict(state_dict)
    if device != "cpu":
        model = model.to(torch.bfloat16)
    assert isinstance(model, ESMC)
    return model

def ESMC_600M_202412(model_path,device: str = "cpu", use_flash_attn: bool = True):
    with torch.device(device):
        model = ESMC(
            d_model=1152,
            n_heads=18,
            n_layers=36,
            tokenizer=get_esmc_model_tokenizers(),
            use_flash_attn=use_flash_attn,
        ).eval()
    state_dict = torch.load(
        model_path,
        map_location=device,
    )
    model.load_state_dict(state_dict)
    if device != "cpu":
        model = model.to(torch.bfloat16)
    assert isinstance(model, ESMC)
    return model

def get_esmc_embedding(model, device, sequence: str):
    """
    获取蛋白质序列的ESMC embedding
    """
    with torch.no_grad():
        protein = ESMProtein(sequence=sequence)
        input_ids = model._tokenize([protein.sequence])
        input_ids = input_ids.to(device)
        
        output = model(input_ids)
        embeddings = output.embeddings

        # 前后会padding起止符
        embedding = embeddings[:, 1:-1, :]  # 形状变为 [1, L, embedding_dim]

    return embedding.float().cpu()[0]  # 取第一个样本的CLS embedding

def process_fasta(input_faa: str, outdir: str, model, device):
    """
    处理FASTA文件，为每条序列生成embedding文件
    显示进度条
    """
    # 确保输出目录存在
    os.makedirs(outdir, exist_ok=True)

    # 读取FASTA文件并获取记录总数用于进度条
    records = list(SeqIO.parse(input_faa, "fasta"))
    total_sequences = len(records)
    print("total_sequences:",total_sequences)
    # 使用tqdm创建进度条
    for record in tqdm(records, desc="Processing sequences", unit="seq"):
        seq_id = record.id
        sequence = str(record.seq)

        # 生成输出文件名
        output_file = os.path.join(outdir, f"{seq_id}.tensor")

        # 如果文件已存在则跳过
        if os.path.exists(output_file):
            continue  # 不再打印跳过信息以保持进度条整洁

        try:
            # 获取embedding
            embedding = get_esmc_embedding(model, device, sequence)
            torch.save(embedding,output_file)

        except Exception as e:
            print(f"\nError processing {seq_id}: {str(e)}")  # 错误信息换行显示，避免干扰进度条


def create_parser():
    parser = argparse.ArgumentParser(
        description="Extract per-token representations and model outputs for sequences in a FASTA file"  # noqa
    )

    parser.add_argument(
        "--model_name",
        type=str,
        choices=["600m", "300m"],  # 在这里限制只能选这两个字符串
        help="esmc model name (600m/300m)",
    )
    parser.add_argument(
        "--model_location",
        type=str,
        help="Model weights file download from huggingface",
    )
    parser.add_argument(
        "--fasta_file",
        type=pathlib.Path,
        help="FASTA file on which to extract representations",
    )
    parser.add_argument(
        "--output_dir",
        type=pathlib.Path,
        help="output directory for extracted representations",
    )
    
    parser.add_argument("--Skip_existing_files",action="store_true", help="Skip if output exists")
    parser.add_argument("--nogpu", action="store_true", help="Do not use GPU even if available")
    
    return parser

def main():
    parser = create_parser()
    args = parser.parse_args()

    device = 'cpu' if args.nogpu or not torch.cuda.is_available() else 'cuda'
    
    # 加载模型    
    print(f"Loading ESMC {args.model_name} model...")
    if args.model_name =='600m':
        client = ESMC_600M_202412(args.model_location,device=device)
    elif args.model_name =='300m':
        client = ESMC_300M_202412(args.model_location,device=device)
    print(f"Model loaded on {device}")

    # 处理FASTA文件, 提取embedding
    print(f"Processing sequences from {args.fasta_file}...")
    process_fasta(args.fasta_file,args.output_dir,client,device)
    print("Processing completed.")

if __name__ == "__main__":
    main()
