import unittest,torch
from torch.nn import functional as F
class PaddedRetention(unittest.TestCase):
 def test_full16_kl_adds_new_mass_penalty_to_conditional_old14(self):
  torch.manual_seed(42)
  logits=torch.randn(5,16,requires_grad=True);teacher=torch.randn(5,14);temperature=2.
  reference=F.softmax(teacher/temperature,dim=1)
  conditional=F.kl_div(F.log_softmax(logits[:,:14]/temperature,dim=1),reference,reduction='batchmean')*temperature**2
  full=F.kl_div(F.log_softmax(logits/temperature,dim=1),F.pad(reference,(0,2)),reduction='batchmean')*temperature**2
  old_mass=F.softmax(logits/temperature,dim=1)[:,:14].sum(1)
  self.assertAlmostEqual(float((full-conditional).detach()),float((-old_mass.log().mean()*temperature**2).detach()),places=5)
  full.backward()
  self.assertTrue(bool((logits.grad[:,14:]>0).all()))
 def test_no_new_mass_recovers_the_original_conditional_objective(self):
  torch.manual_seed(42)
  old=torch.randn(3,14);reference=F.softmax(torch.randn(3,14)/2,dim=1)
  conditional=F.kl_div(F.log_softmax(old/2,dim=1),reference,reduction='batchmean')*4
  full=F.kl_div(F.log_softmax(torch.cat((old,torch.full((3,2),-1000.)),dim=1)/2,dim=1),F.pad(reference,(0,2)),reduction='batchmean')*4
  self.assertAlmostEqual(float(full),float(conditional),places=6)
if __name__=='__main__':unittest.main()
