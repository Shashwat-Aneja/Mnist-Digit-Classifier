import torch,pytest
import evaluate

def test_per_class_macro_and_weighted_f1(monkeypatch):
    class Model:
        def __call__(self,images):return torch.nn.functional.one_hot(torch.tensor([0,0,1]),num_classes=10).float()
    monkeypatch.setattr(evaluate,'load_model',lambda path:Model())
    result=evaluate.evaluate_model(test_loader=[(torch.zeros(3,1,28,28),torch.tensor([0,1,1]))],print_report=False)
    assert result['per_class'][0]['f1']==pytest.approx(2/3)
    assert result['per_class'][2]['f1'] is None
    assert result['macro_f1']==pytest.approx(2/3) and result['weighted_f1']==pytest.approx(2/3)
