import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app


def _jpeg(image):
    ok, encoded = cv2.imencode('.jpg', image)
    assert ok
    return encoded.tobytes()


def test_camera_face_detection_reports_real_no_face_frame_without_decision():
    client = TestClient(app)
    raw = _jpeg(np.full((240, 320, 3), 120, dtype=np.uint8))
    response = client.post('/api/face/detect', files={'file': ('frame.jpg', raw, 'image/jpeg')})
    assert response.status_code == 200
    body = response.json()
    assert body['detected'] is False
    assert body['faces_detected'] == 0
    assert body['source_width'] == 320
    assert body['source_height'] == 240
    assert body['boxes'] == []
    assert 'accepted' not in body


def test_camera_face_detection_rejects_corrupt_frame():
    client = TestClient(app)
    response = client.post('/api/face/detect', files={'file': ('frame.jpg', b'not an image', 'image/jpeg')})
    assert response.status_code == 422
