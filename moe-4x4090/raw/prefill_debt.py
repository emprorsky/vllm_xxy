"""Track only each frontend's not-yet-prefilled token debt; preserve rank affinity."""
from collections import Counter
class PrefillDebt:
 def __init__(self,unit):
  self.unit=unit;self.requests={};self.engines=Counter()
 def add(self,rid,engine,length):
  if rid in self.requests:return
  debt=max(0,length-self.unit)
  if debt:
   self.requests[rid]=(engine,debt);self.engines[engine]+=debt
 def retire(self,rid):
  old=self.requests.pop(rid,None)
  if old:
   engine,debt=old;self.engines[engine]-=debt
   if not self.engines[engine]:self.engines.pop(engine,None)
 def score(self,engine,clients):return self.engines[engine]*clients/self.unit

