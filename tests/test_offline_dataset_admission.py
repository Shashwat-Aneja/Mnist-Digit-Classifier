import pytest
import train
import evaluate

@pytest.mark.parametrize('module',[train,evaluate])
@pytest.mark.parametrize('allow',[True,False])
def test_dataset_receives_explicit_download_policy_without_network(module,allow,monkeypatch):
    class Stop(Exception):pass
    captured=[]
    def dataset(**options):captured.append(options);raise Stop()
    monkeypatch.setattr(module.datasets,'MNIST',dataset)
    if module is evaluate:monkeypatch.setattr(module,'load_model',lambda _:None)
    with pytest.raises(Stop):
        (train.train_model if module is train else evaluate.evaluate_model)(allow_download=allow)
    assert captured[0]['download'] is allow

@pytest.mark.parametrize('module',[train,evaluate])
def test_invalid_policy_rejected_before_model_or_dataset_work(module):
    with pytest.raises(ValueError,match='allow_download'):
        (train.train_model if module is train else evaluate.evaluate_model)(allow_download='no')

def test_evaluation_cli_propagates_offline_policy(monkeypatch):
    calls=[];monkeypatch.setattr(evaluate,'evaluate_model',lambda *a,**kw:calls.append(kw) or {})
    assert evaluate.main(['--no-download','--json'])==0 and calls[0]['allow_download'] is False
