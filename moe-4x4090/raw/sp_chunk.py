"""Return an independent local chunk; materialize padding only on the rank that needs it."""
import torch
import torch.nn.functional as F
def local_chunk(x,world,rank):
 n=x.shape[0];length=(n+world-1)//world;start=min(rank*length,n);valid=min(length,n-start)
 if valid==0:return x.new_zeros((length,*x.shape[1:]))
 piece=x.narrow(0,start,valid)
 if valid==length:return piece.clone()
 return F.pad(piece,(0,0,0,length-valid))

