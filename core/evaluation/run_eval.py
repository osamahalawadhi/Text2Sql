# core/evaluation/run_eval.py
from core.evaluation.evaluator import EvalConfig, PromptEvaluator
from core.sql_generator import SQLGenerator

cfg = EvalConfig(
    dev_json_path="data/spider/dev.json",
    spider_root_dir="data/spider",
    log_dir="results/eval",
    repair_rounds=2,
    max_examples=340,  # ALL examples for the allowed DBs
    shuffle=False,
    allowed_db_ids=["car_1", "flight_2", "pets_1", "world_1"],
)

evaluator = PromptEvaluator(cfg)
df = evaluator.evaluate(SQLGenerator.supported_strategies())

print(df.head())
print("Wrote:", evaluator.jsonl_path)
print("Wrote:", evaluator.summary_csv_path)
