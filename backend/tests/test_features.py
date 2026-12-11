import numpy as np
from app.features import face_features, voice_features, fingerprint_features, early_fusion
import pytest

@pytest.mark.parametrize('extractor',[face_features,voice_features,fingerprint_features])
def test_invalid_bytes_are_rejected(extractor):
    with pytest.raises(Exception): extractor(b'not a biometric file')

def test_early_fusion_normalizes_and_concatenates_feature_blocks():
    fused=early_fusion(np.array([3.,4.]),np.array([0.,12.]))
    assert fused.shape==(4,)
    assert np.allclose(fused,[.6,.8,0.,1.])

def test_early_fusion_rejects_invalid_blocks():
    with pytest.raises(ValueError): early_fusion(np.array([]),np.ones(2))
