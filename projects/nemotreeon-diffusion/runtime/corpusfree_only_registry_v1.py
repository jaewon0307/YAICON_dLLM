"""Standalone CFT recipe without loading corpus-derived control tables.

Scientific comparisons used the shared controller with all control banks
resident. This convenience entry point exposes the same frozen CFT configs
and exact same FastDecoder implementation, with no count-controller instance.
"""
from singleton_compressed_fast_v1 import Decoder,Config
from tree_v2 import Config as TreeConfig
CONFIGS={'lazy128_h64_k8':TreeConfig('lazy128_h64_k8',nodes=128,horizon=64,topk=8)}
for name,use_z in [('corpusfree_ratio128',True),('corpusfree_energy128',False)]:
    CONFIGS[name]=Config(name,nodes=128,horizon=64,topk=8,strength=1.,clip=4.,projection_rank=128,use_log_normalizers=use_z)
