from fastapi.testclient import TestClient
from app.main import app
def test_health_endpoint_available():
    client=TestClient(app)
    assert client.get("/api/v1/health").status_code==200
    summary=client.get("/api/v1/pca/summary")
    assert summary.status_code==200
    assert client.get("/api/v1/pca/explained-variance").status_code==200
    assert client.get("/api/v1/pca/components").status_code==200
    assert client.get("/api/v1/clusters/summary").status_code==200
    features={name: 1 for name in summary.json()["feature_names"]}
    assert client.post("/api/v1/analyze",json={"features":features}).status_code==200
    assert client.post("/api/v1/analyze",json=features).status_code==200
    assert client.post("/api/v1/analyze",json={"features":{}}).status_code==422
