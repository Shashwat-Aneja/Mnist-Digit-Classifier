import pytest
import torch
import predict as m

def test_threshold_tags_single_and_batched_predictions_without_losing_evidence(monkeypatch):
    class Model:
        def __call__(self,batch):return torch.zeros((len(batch),10))
    monkeypatch.setattr(m,'load_model',lambda _:Model())
    monkeypatch.setattr(m,'preprocess_image',lambda *a,**kw:torch.zeros(1,1,28,28))
    one=m.predict('unused',print_report=False,min_confidence=0.5)
    assert one['accepted'] is False and one['predicted_digit']==0 and one['confidence']==pytest.approx(0.1)
    assert all(x['accepted'] is False for x in m.predict_batch(['a','b'],min_confidence=0.5,batch_size=1))
    assert 'accepted' not in m.predict('unused',print_report=False)

def test_threshold_boundary_is_inclusive():
    assert m._rank_predictions(torch.tensor([0.5,0.5]+[0.]*8),3,min_confidence=0.5)['accepted'] is True

@pytest.mark.parametrize('value',[True,-0.1,1.1,float('nan'),'0.5'])
def test_invalid_threshold_rejected_before_model_work(value,monkeypatch):
    monkeypatch.setattr(m,'load_model',lambda _:pytest.fail('must reject before loading'))
    with pytest.raises(ValueError,match='min_confidence'):m.predict('unused',min_confidence=value)
    with pytest.raises(ValueError,match='min_confidence'):list(m.iter_predictions(['unused'],min_confidence=value))
