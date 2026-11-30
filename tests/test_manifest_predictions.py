import json
import pytest
import predict as app

def test_manifest_order_paths_and_batch_size(tmp_path,monkeypatch,capsys):
    manifest=tmp_path/'images.txt';manifest.write_text('a.png\n\nb.png\n')
    captured=[]
    def predictions(paths,**options):
        captured.append((list(paths),options))
        yield {'digit':1};yield {'digit':2}
    monkeypatch.setattr(app,'iter_predictions',predictions)
    assert app.main(['--images-file',str(manifest),'--batch-size','2'])==0
    records=[json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r['prediction']['digit'] for r in records]==[1,2]
    assert records[0]['path']==str(tmp_path/'a.png') and captured[0][1]['batch_size']==2

def test_manifest_configuration_fails_before_model_access(tmp_path,monkeypatch):
    monkeypatch.setattr(app,'iter_predictions',lambda *a,**kw:pytest.fail('model access'))
    manifest=tmp_path/'empty.txt';manifest.write_text('')
    with pytest.raises(SystemExit) as exc:app.main(['--images-file',str(manifest)])
    assert exc.value.code==2
