from pathlib import Path
import ast,json,pytest
class Count:
 def pytest_collection_finish(self,session):
    tests={(str(i.path),i.cls,i.originalname) for i in session.items}
    rows=[i for i in session.items if hasattr(i,'callspec')]
    params={(str(i.path),i.cls,i.originalname) for i in rows}
    result=dict(definitions=len(tests),parameterized=len(params),expanded=len(rows),collected=len(session.items))
    print(result)
    Path(__file__).with_name("collected.json").write_text(json.dumps(result))
raise SystemExit(pytest.main(["--collect-only","-o","addopts=","--import-mode=importlib","-p","no:cacheprovider","-q"],plugins=[Count()]))
