import math
import pytest
import torch
import evaluate as m

def test_log_loss_weights_samples_not_batches_and_respects_limit(monkeypatch):
    class Model:
        def __call__(self,images):
            result=torch.zeros((len(images),10))
            result[:,0]=images[:,0,0,0]
            return result
    monkeypatch.setattr(m,'load_model',lambda _:Model())
    images=torch.zeros(3,1,28,28);images[:,0,0,0]=torch.tensor([0.,2.,4.])
    loader=[(images[:1],torch.tensor([0])),(images[1:],torch.tensor([0,0]))]
    report=m.evaluate_model(test_loader=loader,print_report=False,max_samples=2)
    assert report['samples']==2
    assert report['negative_log_likelihood']==pytest.approx((math.log(10)+math.log1p(9*math.exp(-2)))/2)

def test_large_wrong_logits_produce_finite_log_loss(monkeypatch):
    class Model:
        def __call__(self,images):
            out=torch.zeros((len(images),10));out[:,1]=1000;return out
    monkeypatch.setattr(m,'load_model',lambda _:Model())
    report=m.evaluate_model(test_loader=[(torch.zeros(1,1,28,28),torch.tensor([0]))],print_report=False)
    assert report['negative_log_likelihood']==pytest.approx(1000)
