import pytest
import torch
import evaluate as m

def test_uniform_confidence_calibration_uses_actual_unequal_truncated_samples(monkeypatch):
    class Model:
        def __call__(self,images):return torch.zeros(len(images),10)
    monkeypatch.setattr(m,'load_model',lambda _:Model())
    images=torch.zeros(4,1,28,28);labels=torch.tensor([0,1,2,3])
    report=m.evaluate_model(test_loader=[(images[:1],labels[:1]),(images[1:],labels[1:])],max_samples=3,print_report=False,calibration_bins=5)
    assert report['samples']==3
    assert report['expected_calibration_error']==pytest.approx(abs(1/3-.1))
    assert report['calibration_bins'][0]['count']==3
    assert report['calibration_bins'][0]['mean_confidence']==pytest.approx(.1)
    assert all(row['accuracy'] is None for row in report['calibration_bins'][1:])
    assert 'expected_calibration_error' not in m.evaluate_model(test_loader=[(images,labels)],print_report=False)

def test_confidence_one_belongs_to_last_bin(monkeypatch):
    class Model:
        def __call__(self,images):
            logits=torch.zeros(len(images),10);logits[:,0]=1000;return logits
    monkeypatch.setattr(m,'load_model',lambda _:Model())
    report=m.evaluate_model(test_loader=[(torch.zeros(1,1,28,28),torch.tensor([0]))],calibration_bins=10,print_report=False)
    assert report['calibration_bins'][-1]['count']==1 and report['expected_calibration_error']==0

@pytest.mark.parametrize('value',[0,True,101,'5'])
def test_bad_bin_count_precedes_model_loading(value,monkeypatch):
    monkeypatch.setattr(m,'load_model',lambda _:pytest.fail('no model work'))
    with pytest.raises(ValueError,match='calibration_bins'):m.evaluate_model(calibration_bins=value)


def test_actual_cli_displays_calibration_and_keeps_json_clean(monkeypatch,capsys):
    import json
    class Model:
        def __call__(self,images):return torch.zeros(len(images),10)
    monkeypatch.setattr(m,'load_model',lambda _:Model())
    loader=[(torch.zeros(1,1,28,28),torch.tensor([0]))]
    original=m.evaluate_model
    monkeypatch.setattr(m,'evaluate_model',lambda *a,**kw:original(*a,test_loader=loader,**kw))
    assert m.main(['--calibration-bins','2','--no-download'])==0
    text=capsys.readouterr().out
    assert 'Expected Calibration Error: 0.900000' in text
    assert 'Confidence bin | Samples | Accuracy | Mean confidence' in text
    assert '[0.000, 0.500) | 1 | 1.000000 | 0.100000' in text
    assert '[0.500, 1.000] | 0 | N/A | N/A' in text
    assert m.main(['--calibration-bins','2','--no-download','--json'])==0
    payload=json.loads(capsys.readouterr().out)
    assert payload['expected_calibration_error']==pytest.approx(.9)

def test_default_human_report_remains_accuracy_only(monkeypatch,capsys):
    class Model:
        def __call__(self,images):return torch.zeros(len(images),10)
    monkeypatch.setattr(m,'load_model',lambda _:Model())
    m.evaluate_model(test_loader=[(torch.zeros(1,1,28,28),torch.tensor([0]))],print_report=True)
    text=capsys.readouterr().out
    assert 'Test Accuracy:' in text and 'Calibration' not in text and 'Confidence bin' not in text
