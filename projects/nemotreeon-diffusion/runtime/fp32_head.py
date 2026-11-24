"""BF16 operands with FP32 output, using the installed cuBLAS GemmEx ABI.

Inference-only: no parameter updates, no autograd, no CUDA compilation, and no
FP32 copy of the vocabulary matrix. The accumulation/output policy is explicit.
"""
import ctypes
from pathlib import Path

import torch
from torch import nn


class FP32OutputHead(nn.Module):
    def __init__(self, original):
        super().__init__()
        assert original.weight.dtype in (torch.bfloat16,torch.float16)
        self.operand_type = 14 if original.weight.dtype == torch.bfloat16 else 2
        assert original.bias is None
        self.weight = original.weight
        self.in_features = original.in_features
        self.out_features = original.out_features
        library = Path(torch.__file__).resolve().parents[1]/'nvidia/cublas/lib/libcublas.so.11'
        self.library = ctypes.CDLL(str(library))
        self.gemm = self.library.cublasGemmEx
        self.gemm.argtypes = [ctypes.c_void_p,ctypes.c_int,ctypes.c_int,
                              ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,
                              ctypes.c_void_p,ctypes.c_int,ctypes.c_int,
                              ctypes.c_void_p,ctypes.c_int,ctypes.c_int,
                              ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,
                              ctypes.c_int,ctypes.c_int]
        self.gemm.restype = ctypes.c_int
        self.set_stream = self.library.cublasSetStream_v2
        self.set_stream.argtypes = [ctypes.c_void_p,ctypes.c_void_p]
        self.set_stream.restype = ctypes.c_int

    @torch.no_grad()
    def forward(self, x):
        assert x.is_cuda and x.dtype == self.weight.dtype
        flat = x.reshape(-1,self.in_features).contiguous()
        output = torch.empty((flat.shape[0],self.out_features),device=x.device,dtype=torch.float32)
        handle = ctypes.c_void_p(torch.cuda.current_blas_handle())
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        status = self.set_stream(handle,stream)
        if status: raise RuntimeError(f'cublasSetStream failed: {status}')
        alpha,beta = ctypes.c_float(1),ctypes.c_float(0)
        # Column-major view: (W row-major)^T @ (X row-major)^T -> Y^T.
        status = self.gemm(handle,1,0,self.out_features,flat.shape[0],self.in_features,
                           ctypes.byref(alpha),ctypes.c_void_p(self.weight.data_ptr()),self.operand_type,self.in_features,
                           ctypes.c_void_p(flat.data_ptr()),self.operand_type,self.in_features,
                           ctypes.byref(beta),ctypes.c_void_p(output.data_ptr()),0,self.out_features,
                           68,99)
        if status: raise RuntimeError(f'cublasGemmEx failed: {status}')
        return output.reshape(*x.shape[:-1],self.out_features)
