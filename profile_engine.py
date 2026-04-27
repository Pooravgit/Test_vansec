import time
import pandas as pd
import sys

sys.path.insert(0, r'C:\Users\Poorav Satija\.gemini\antigravity\scratch')
from backend.model_runtime import ModelRuntime
from backend.sequence_engine import SequentialSimulationEngine

runtime = ModelRuntime()
runtime.load_models(r'C:\Users\Poorav Satija\.gemini\antigravity\scratch\results\models')

df = pd.read_csv(
    r'C:\Users\Poorav Satija\.gemini\antigravity\scratch\data\veremi_final_dataset\veremi_received_bsms.csv',
    nrows=500
)
col = "sender_pseudo"
print(f"Rows: {len(df)}, unique {col}: {df[col].nunique()}")

t0 = time.time()
engine = SequentialSimulationEngine(runtime)
result = engine.run(df, dataset_id='test', max_rows=500)
t1 = time.time()
print(f"Total time: {t1-t0:.2f}s, frames: {len(result['frames'])}")
