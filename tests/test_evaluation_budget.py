import torch,pytest
import evaluate

def test_sample_budget_slices_last_batch_and_stops_loader(monkeypatch):
    sizes=[]
    class Model:
        def __call__(self,images):
            sizes.append(len(images))
            return torch.nn.functional.one_hot(torch.zeros(len(images),dtype=torch.int64),num_classes=10).float()
    monkeypatch.setattr(evaluate,'load_model',lambda path:Model())
    def loader():
        yield torch.zeros(3,1,28,28),torch.tensor([0,1,2])
        pytest.fail('must not request another batch after reaching limit')
    result=evaluate.evaluate_model(test_loader=loader(),max_samples=2,print_report=False)
    assert sizes==[2] and result['samples']==2 and result['sample_limit']==2 and result['limit_reached'] is True

@pytest.mark.parametrize('limit',[True,0,-1,1000001])
def test_bad_budget_precedes_model_loading(monkeypatch,limit):
    monkeypatch.setattr(evaluate,'load_model',lambda path:pytest.fail('model access'))
    with pytest.raises(ValueError,match='max_samples'):evaluate.evaluate_model(max_samples=limit)
