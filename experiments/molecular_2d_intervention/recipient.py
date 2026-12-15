"""Split a frozen MLX decoder at the middle residual, replace one position, resume."""
from pathlib import Path
import sys

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask
from mlx_lm.utils import load_model
import numpy as np

from .prepare import MODELS, digest, tokenizer


def padded(seqs):
    lengths=np.array(list(map(len,seqs)),np.int32)
    ids=np.zeros((len(seqs),max(lengths)),np.int32)
    for row,seq in zip(ids,seqs):
        row[:len(seq)]=seq
    return mx.array(ids),lengths


class Recipient:
    def __init__(self,path,tag):
        spec=MODELS[tag]
        if {k:digest(path/k) for k in spec["files"]}!=spec["files"]:
            raise ValueError("Unexpected recipient bytes")
        if {f.name for f in path.glob("model*.safetensors")}!={k for k in spec["files"] if k.endswith(".safetensors")}:
            raise ValueError("Unexpected weight shards")
        self.encode=tokenizer(path,tag)
        self.model,_=load_model(path,lazy=True)
        self.model.set_dtype(mx.bfloat16)
        self.model.eval()
        mx.eval(self.model.parameters())
        self.body=self.model.model
        self.gemma=tag=="gemma"
        self.cut=spec["blocks"]
        if self.cut*2!=len(self.body.layers) or not (self.gemma or self.model.args.tie_word_embeddings):
            raise ValueError("Unexpected architecture")

    def lower(self,ids):
        h=self.body.embed_tokens(ids)
        if self.gemma:
            h=h*(self.body.args.hidden_size**0.5)
        mask=create_attention_mask(h,None,return_array=self.gemma)
        for layer in self.body.layers[:self.cut]:
            h=layer(h,mask,None)
        return h,mask

    def upper(self,h,mask,pos=None,patch=None):
        if patch is not None:
            h=mx.concatenate([h[:,:pos],patch[:,None,:].astype(h.dtype),h[:,pos+1:]],axis=1)
        for layer in self.body.layers[self.cut:]:
            h=layer(h,mask,None)
        return self.body.norm(h)

    def head(self,h):
        logits=self.body.embed_tokens.as_linear(h)
        if self.gemma:
            k=self.model.final_logit_softcapping
            logits=mx.tanh(logits/k)*k
        return logits.astype(mx.float32)

    def check(self):
        a=self.encode("Sample: text")
        pos=len(a)-1
        ids,_=padded([a+[22,33],a+[44,55]])
        h,mask=self.lower(ids)
        y=self.head(self.upper(h,mask,pos,h[:,pos]))
        def err(x):
            return float(mx.max(mx.abs(x)).item())
        errors=dict(native=err(y-self.model(ids).astype(mx.float32)),
                    prefix=err(y[0,:pos+1]-y[1,:pos+1]))
        if max(errors.values())>0:
            raise ValueError(errors)
        z=self.head(self.upper(h,mask,pos,mx.zeros_like(h[:,pos])))
        change=err(z[:,pos]-y[:,pos])
        if not change>0 or err(z[:,:pos]-y[:,:pos])>0:
            raise ValueError("Patch not localized")
        return dict(**errors,zero_patch_change=change)

    def extract(self,seqs):
        states=[]
        for i in range(0,len(seqs),64):
            ids,lens=padded(seqs[i:i+64])
            h,_=self.lower(ids)
            last=h[mx.arange(len(lens)),mx.array(lens-1)]
            states.append(np.asarray(last.astype(mx.float32)))
        return np.concatenate(states)


if __name__=="__main__":
    print(Recipient(Path(sys.argv[2]),sys.argv[1]).check())
