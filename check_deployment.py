import ast
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / 'preprocessing_data'))
source = root / 'app/app.py'
tree = ast.parse(source.read_text(encoding='utf-8'))
names = {'get_project_root', 'load_inference_config', 'load_pipeline_for_model'}
ns = dict(globals(), __file__=str(source))
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], type_ignores=[]), str(source), 'exec'), ns)
ns['ROOT_DIR'] = ns['get_project_root']()
assert ns['ROOT_DIR'] == root, 'Deployment must contain its own model/configs/inference.json'
config = ns['load_inference_config']()
sample = pd.read_csv(root / 'data/raw/Obfuscated-MalMem2022.csv', nrows=3)
for model_id in config['models']:
    pipeline, _ = ns['load_pipeline_for_model'](model_id, config)
    X = sample[list(pipeline.feature_names_in_)]
    assert X.shape[1] == config['feature_count']
    probabilities = pipeline.predict_proba(X)
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1)
    print('PASS inference:', model_id, flush=True)
app = AppTest.from_file(str(source)).run(timeout=60)
assert not app.exception, [e.message for e in app.exception]
assert not app.error, [e.value for e in app.error]
print('PASS Streamlit startup', flush=True)
