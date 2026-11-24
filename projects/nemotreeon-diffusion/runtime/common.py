"""Portable I/O wrapper; decoder/scoring mathematics live in frozen modules.

The source experiment's load_model and timed behavior is retained. Only paths,
cohort I/O, and metadata are provided by the share-package command-line runner.
"""
from pathlib import Path
import os,sys,time
import torch
from peft import PeftModel
from transformers import AutoModel,AutoTokenizer

ROOT=Path(os.environ.get('NEMOTREEON_ROOT',Path(__file__).resolve().parents[1])).resolve()
CAMPAIGN=Path(os.environ.get('NEMOTREEON_BANK_ROOT',ROOT)).resolve()
sys.path.insert(0,str(ROOT/'upstream'))
import evaluate as upstream

def load_model(dtype='bf16',adapter='bundled',head='native'):
    assert 'HOME' not in os.environ,'Use env -u HOME python ... after sourcing env.sh'
    path=Path(os.environ.get('NEMOTREEON_MODEL_DIR',ROOT/'models/Nemotron-Labs-Diffusion-8B'))
    tok=AutoTokenizer.from_pretrained(path,trust_remote_code=True,local_files_only=True)
    model=AutoModel.from_pretrained(path,trust_remote_code=True,local_files_only=True,
        dtype={'bf16':torch.bfloat16,'fp16':torch.float16,'fp32':torch.float32}[dtype]).to('cuda').eval()
    if adapter=='bundled':model=PeftModel.from_pretrained(model,str(path/'linear_spec_lora'),is_trainable=False).model.eval()
    if head=='fp32':
        from fp32_head import FP32OutputHead
        model.diffusion_head=FP32OutputHead(model.diffusion_head)
    model.requires_grad_(False)
    return model,tok

def timed(fn):
    torch.cuda.synchronize();start=time.perf_counter();result=fn();torch.cuda.synchronize()
    return result,time.perf_counter()-start

def prompt_ids(tok,task,question):
    spec=upstream.TASKS['gsm8k' if task=='gsm8k' else 'math-500']
    text=spec.instruction+question
    prompt=tok.apply_chat_template([{'role':'user','content':text}],tokenize=False,add_generation_prompt=True)
    return tok(prompt,return_tensors='pt').input_ids.to('cuda')
