"""Run the whole project: data -> training -> evaluation.

Run:  python -m src.pipeline.run_all
"""

from src.pipeline import data_stage, evaluate_stage, train_stage

if __name__ == "__main__":
    data_stage.run()
    train_stage.run()
    evaluate_stage.run()
