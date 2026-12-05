"""Run the whole pipeline end to end:  python run_all.py"""
from src import load_data, run_sql, eda, train, score_policy, export_powerbi

for step in [load_data, run_sql, eda, train, score_policy, export_powerbi]:
    print(f"\n######## {step.__name__} ########")
    step.main()
