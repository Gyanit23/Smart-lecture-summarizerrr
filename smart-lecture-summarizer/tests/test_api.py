import pytest

from app import create_app

TEXT = (
    "An operating system is the software that manages computer hardware and provides services. "
    "A process is a program that is currently being executed by the processor. "
    "The scheduler decides which process in the ready queue gets the processor next. "
    "Round robin gives each process a fixed time slice called a quantum. "
    "Round robin is fair because every process gets the processor regularly. "
    "Priority scheduling runs the process with the highest priority first. "
    "Aging increases the priority of waiting processes to prevent starvation. "
    "A context switch happens whenever the processor moves from one process to another."
)


@pytest.fixture()
def client(tmp_path):
    app = create_app(
        {
            "TESTING": True,
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{tmp_path / 'test.db'}",
            "UPLOAD_FOLDER": str(tmp_path / "uploads"),
        }
    )
    return app.test_client()


def test_health_and_index(client):
    assert client.get("/api/health").get_json()["database"] is True
    assert client.get("/").status_code == 200


def test_full_crud_flow(client):
    r = client.post("/api/lectures", json={"title": "OS", "text": TEXT, "num_questions": 4})
    assert r.status_code == 201
    lec = r.get_json()
    assert lec["status"] == "completed" and lec["summary"] and 1 <= len(lec["questions"]) <= 4
    lid = lec["id"]

    assert client.get(f"/api/lectures/{lid}").get_json()["transcript"]
    listing = client.get("/api/lectures?q=OS").get_json()
    assert listing["total"] == 1 and "transcript" not in listing["items"][0]

    assert client.put(f"/api/lectures/{lid}", json={"title": "Renamed"}).get_json()["title"] == "Renamed"
    assert client.put(f"/api/lectures/{lid}", json={"title": " "}).status_code == 400

    regen = client.post(f"/api/lectures/{lid}/regenerate", json={"summary_ratio": 0.6, "num_questions": 2})
    assert len(regen.get_json()["questions"]) <= 2
    assert len(client.get(f"/api/lectures/{lid}/questions").get_json()) <= 2

    exp = client.get(f"/api/lectures/{lid}/export")
    assert exp.status_code == 200 and b"SUMMARY" in exp.data

    assert client.delete(f"/api/lectures/{lid}").status_code == 200
    assert client.get(f"/api/lectures/{lid}").status_code == 404


def test_validation(client):
    assert client.post("/api/lectures", json={}).status_code == 400
    assert client.post("/api/lectures", json={"text": "too short"}).status_code == 400
    import io
    bad = client.post("/api/lectures", data={"audio": (io.BytesIO(b"x"), "notes.pdf")}, content_type="multipart/form-data")
    assert bad.status_code == 400


def test_text_benchmark_endpoint(client):
    r = client.post("/api/benchmarks/run", json={"mode": "text"})
    assert r.status_code == 201 and r.get_json()["results"]
    data = client.get("/api/benchmarks").get_json()
    assert data["items"] and data["average"]["rouge1"] is not None
