import numpy as np
import pytest
from app.verification import pair, split_participants, train, decide, _curve, _select_threshold

def test_pair_vector_shape_and_symmetry():
    a=np.array([1.,2.,3.]); b=np.array([3.,2.,1.])
    assert pair(a,b).shape==(7,)
    assert np.allclose(pair(a,b),pair(b,a))

def test_evaluation_users_never_leak_into_training_users():
    training,validation,evaluation=split_participants(['a','b','c','d','e','f'])
    assert not set(training).intersection(validation)
    assert not set(training).intersection(evaluation)
    assert not set(validation).intersection(evaluation)
    assert set(training).union(validation,evaluation)==set('abcdef')
    assert len(training)>=2 and len(validation)>=2 and len(evaluation)>=2

def test_pair_includes_genuine_label_by_training():
    rows=[(u,np.array([i+(0 if u in ('a','b','c') else 10),float(i),1.])) for u in 'abcdef' for i in range(3)]
    result=train('test',rows,'svm',persist=False)
    assert result['pairs_train']>0 and result['pairs_validation']>0 and result['pairs_test']>0
    assert result['participants_train']==result['participants_validation']==result['participants_test']==2
    assert result['genuine_trials_test']>0 and result['impostor_trials_test']>0
    assert result['score_direction'].startswith('higher means stronger genuine-match evidence')
    assert isinstance(result['predicts_all_impostor'],bool)
    assert isinstance(result['all_test_scores_tied'],bool)
    assert 0<=result['far']<=1 and 0<=result['frr']<=1 and 0<=result['eer']<=1

def test_insufficient_samples_rejected():
    with pytest.raises(ValueError,match='six participants'):
        train('face',[('only',np.ones(3)),('only',np.zeros(3))])

def test_eer_interpolates_crossing_instead_of_selecting_bad_endpoint():
    result=_curve(np.array([0,0,1,1]),np.array([.25,.25,.25,.25]))
    assert result['eer']==pytest.approx(.5)
    assert result['eer_threshold']==pytest.approx(.25)
    assert result['eer_far']==pytest.approx(result['eer_frr'])

def test_threshold_selected_from_validation_scores():
    threshold,far,frr,candidates=_select_threshold(np.array([0,0,1,1]),np.array([.1,.2,.8,.9]))
    assert threshold==pytest.approx(.8)
    assert far==0 and frr==0
    assert candidates>=4

def test_missing_model_fails_closed(monkeypatch):
    import app.verification as verification
    from pathlib import Path
    monkeypatch.setattr(verification,'MODEL_DIR',Path(__file__).parent/'models_that_do_not_exist')
    with pytest.raises(LookupError,match='Model not trained'):
        decide('face','svm',np.ones(2),np.zeros(2))
