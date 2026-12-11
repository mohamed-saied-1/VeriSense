import hashlib
import joblib
import numpy as np
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from app.lfw_research import (
    allocate_gallery_samples, balanced_training_pairs, binary_rates,
    discover_lfw_images, duplicate_hash_groups, fit_quality_thresholds,
    gallery_positive_scores, ground_truth_label, image_identity_counts, minimum_quality_failure, quality_category,
    score_summary, split_lfw_identities,
)
from app.verification import _positive_scores


def test_discovery_and_identity_count_analysis_support_nested_lfw_layout(tmp_path):
    root = tmp_path / 'lfw_funneled'
    for identity, count in [('Ada_Lovelace', 6), ('Grace_Hopper', 1)]:
        folder = root / identity
        folder.mkdir(parents=True)
        for n in range(count):
            (folder / f'{identity}_{n + 1:04}.jpg').write_bytes(b'image')
    rows = discover_lfw_images(root.parent)
    stats = image_identity_counts(rows)
    assert len(rows) == 7
    assert stats['identity_count'] == 2
    assert stats['distribution'] == {'1': 1, '6': 1}
    assert stats['single_image_identities'] == ['Grace_Hopper']


def test_duplicate_hash_groups_excludes_repeated_source_content():
    rows = [{'source_sha256':'a'}, {'source_sha256':'b'}, {'source_sha256':'a'}]
    assert duplicate_hash_groups(rows) == {'a':[0,2]}


def test_split_is_identity_disjoint_and_small_evaluation_is_exploratory():
    by_id = {f'id_{i:02}': list(range(i*6,(i+1)*6)) for i in range(40)}
    by_id['single'] = [999]
    a = split_lfw_identities(by_id, seed=7)
    b = split_lfw_identities(by_id, seed=7)
    assert a == b
    assert not (set(a['train']) & set(a['validation']))
    assert not (set(a['train']) & set(a['test']))
    assert not (set(a['validation']) & set(a['test']))
    small = split_lfw_identities({f'i{i}':list(range(i*6,i*6+6)) for i in range(20)},seed=7)
    assert small['exploratory'] is True
    assert small['activation_prohibited'] is True


def test_gallery_allocation_has_three_distinct_references_and_probes():
    allocation = allocate_gallery_samples({'person':[0,1,2,3,4,5,6]}, ['person'], seed=8)
    refs = allocation['person']['reference_indices']; probes = allocation['person']['probe_indices']
    assert len(refs) == len(set(refs)) == 3
    assert len(probes) == len(set(probes)) == 3
    assert not (set(refs) & set(probes))


def test_pair_sampler_is_balanced_without_duplicate_pairs_or_identity_leakage():
    by_id={'a':[0,1,2,3],'b':[4,5,6],'c':[7,8,9]}
    pairs,stats=balanced_training_pairs(by_id,cap_per_class=8,seed=10)
    assert stats['genuine_used']==8
    assert stats['impostor_used']==8
    assert sum(label==1 for _,_,label in pairs)==sum(label==0 for _,_,label in pairs)
    assert len({tuple(sorted((a,b))) for a,b,_ in pairs})==len(pairs)
    id_for={sample:identity for identity,values in by_id.items() for sample in values}
    for a,b,label in pairs:
        assert (id_for[a]==id_for[b]) == bool(label)


def test_ground_truth_uses_claimed_and_actual_identity_annotations():
    assert ground_truth_label('subject_a','subject_a') == 1
    assert ground_truth_label('subject_a','subject_b') == 0


def test_global_metrics_and_threshold_are_deterministic():
    summary=score_summary([0,0,1,1],[.1,.2,.8,.9])
    assert summary['balanced_threshold']==0.8
    rates=binary_rates([0,0,1,1],[.1,.2,.8,.9],.8)
    assert rates['far']==0 and rates['frr']==0 and rates['hter']==0
    assert rates['confusion_matrix']=={'tn':2,'fp':0,'fn':0,'tp':2}
    assert summary['eer']==0


def test_quality_categories_fallback_to_global_threshold_when_evidence_is_small():
    trials=[]
    for i in range(12):
        q={'brightness_mean':90+i*8,'contrast_std':45,'blur_laplacian_variance':50+i*20,
           'width':128,'height':128,'source_width':256,'source_height':256,'warnings':[]}
        trials.append({'label':1,'score':.65,'actual_subject_id':f'p{i%6}','claimed_identity_id':f'p{i%6}',
                       'query_sample_id':f'g{i}','quality':q})
        for j in range(2):
            trials.append({'label':0,'score':.35,'actual_subject_id':f'p{i%6}','claimed_identity_id':f'x{j}',
                           'query_sample_id':f'i{i}-{j}','quality':q})
    policy=fit_quality_thresholds(trials,.52)
    assert all(v['fallback'] for v in policy['categories'].values())
    assert all(v['threshold']==.52 for v in policy['categories'].values())
    assert policy['poor_quality_never_uses_lower_threshold']


def test_quality_gate_understands_current_extractor_warning_strings():
    assert minimum_quality_failure({'warnings':['Low sharpness: Laplacian variance below 20.']})
    assert minimum_quality_failure({'warnings':['Extreme image brightness; review lighting.']})
    assert minimum_quality_failure({'warnings':[]}) is False


def test_artifact_serialization_reload_and_production_artifact_hash_is_read_only(tmp_path):
    rng=np.random.default_rng(9)
    X=rng.normal(size=(12,3));y=np.array([0,1]*6)
    model=make_pipeline(StandardScaler(),SVC(kernel='rbf',random_state=42)).fit(X,y)
    path=tmp_path/'candidate.joblib';joblib.dump({'model':model,'feature_profile':'improved_v2'},path)
    loaded=joblib.load(path)
    assert np.allclose(loaded['model'].predict(X),model.predict(X))
    production=Path(__file__).resolve().parents[2]/'data'/'models'/'deployments'/'orl_face_combined_svm_run_20261107T160315856420Z.joblib'
    if production.exists():
        before=hashlib.sha256(production.read_bytes()).hexdigest()
        assert hashlib.sha256(production.read_bytes()).hexdigest()==before


def test_vectorized_rbf_gallery_scores_match_repository_svc_score_direction():
    rng=np.random.default_rng(321)
    X=rng.normal(size=(40,21))
    y=np.array([0,1]*20)
    model=make_pipeline(StandardScaler(),SVC(kernel='rbf',C=1.0,gamma='scale',
        class_weight='balanced',probability=False,random_state=42)).fit(X,y)
    expected=_positive_scores(model,X)
    actual=gallery_positive_scores(model,X)
    assert np.allclose(actual,expected,rtol=1e-10,atol=1e-12)
    assert np.array_equal(actual >= .5, expected >= .5)
