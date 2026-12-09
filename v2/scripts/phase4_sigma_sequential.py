"""Canonical K/sigma input for the preserved sequential actor family.

The original feature stack supplied K/mean_price and log(sigma/mean_price)
alongside its K/sigma features. Convert the former pair BEFORE its learned
linear layer. Parameter shapes/names remain load-compatible; the version
changes because the feature meaning changes. This is not used by the running
objective-only v1 pilot, whose source and function remain unchanged.
"""
import torch
from torch import nn
from phase4_sequential_actor import SequentialTripPolicy


class SigmaCommonLinear(nn.Linear):
    @staticmethod
    def canonical_input(x):
        # Last eight coordinates are the documented global common features.
        k_over_sigma=x[...,-8]*torch.exp(-x[...,-7])
        return torch.cat((x[...,:-8],torch.log1p(k_over_sigma)[...,None],x[...,-7:]),-1)

    def forward(self,x):return super().forward(self.canonical_input(x))


class SigmaSequentialTripPolicy(SequentialTripPolicy):
    version='sequential_history_sigma_v2'

    def __init__(self,width=96):
        super().__init__(width)
        old=self.features.global_net[0]
        canonical=SigmaCommonLinear(old.in_features,old.out_features,bias=old.bias is not None)
        canonical.load_state_dict(old.state_dict());self.features.global_net[0]=canonical
