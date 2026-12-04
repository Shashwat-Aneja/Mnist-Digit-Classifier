import pytest
import torch
import evaluate as m

def test_top_k_accuracy_uses_evaluated_samples_and_stable_ties(monkeypatch):
    class Model:
        def __call__(self,images):
            logits=torch.zeros(len(images),10);logits[:,1]=2;return logits
    monkeypatch.setattr(m,'load_model',lambda _:Model())
    images=torch.zeros(3,1,28,28);labels=torch.tensor([0,1,9])
    report=m.evaluate_model(test_loader=[(images[:1],labels[:1]),(images[1:],labels[1:])],print_report=False,max_samples=2,top_k=2)
    assert report['samples']==2 and report['accuracy']==50 and report['top_k_correct']==2 and report['top_k_accuracy']==100
    default=m.evaluate_model(test_loader=[(images,labels)],print_report=False)
    assert 'top_k_accuracy' not in default

@pytest.mark.parametrize('k',[0,True,11,'2'])
def test_invalid_top_k_rejected_before_model_loading(k,monkeypatch):
    monkeypatch.setattr(m,'load_model',lambda _:pytest.fail('must reject before model work'))
    with pytest.raises(ValueError,match='top_k'):m.evaluate_model(top_k=k)
