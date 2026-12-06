import pytest
import torch
import evaluate as m

def test_brier_score_is_sample_weighted_and_respects_truncation(monkeypatch):
    class Model:
        def __call__(self,images):return torch.zeros(len(images),10)
    monkeypatch.setattr(m,'load_model',lambda _:Model())
    images=torch.zeros(4,1,28,28);labels=torch.tensor([0,1,2,3])
    report=m.evaluate_model(test_loader=[(images[:1],labels[:1]),(images[1:],labels[1:])],max_samples=3,print_report=False,probability_metrics=True)
    assert report['samples']==3 and report['brier_score']==pytest.approx(.9)
    assert 'brier_score' not in m.evaluate_model(test_loader=[(images,labels)],print_report=False)

def test_confident_wrong_predictions_have_near_two_loss(monkeypatch):
    class Model:
        def __call__(self,images):
            logits=torch.zeros(len(images),10);logits[:,1]=100;return logits
    monkeypatch.setattr(m,'load_model',lambda _:Model())
    report=m.evaluate_model(test_loader=[(torch.zeros(1,1,28,28),torch.tensor([0]))],probability_metrics=True,print_report=False)
    assert report['brier_score']==pytest.approx(2)

@pytest.mark.parametrize('value',[None,1,'false',[]])
def test_invalid_probability_mode_precedes_model_loading(value,monkeypatch):
    monkeypatch.setattr(m,'load_model',lambda _:pytest.fail('no model load'))
    with pytest.raises(ValueError,match='probability_metrics'):m.evaluate_model(probability_metrics=value)
