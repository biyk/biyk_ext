# arent/gen_and_train_route.py — полный цикл: генерация + обучение скилла «проложить маршрут»
#
# Запуск:
#   cd server
#   arent\.venv\Scripts\python.exe arent\gen_and_train_route.py --count 400 --epochs 20
#
# Что делает:
#   1. Проверяет GRID_LETTERS (должен быть '~')
#   2. Генерирует датасет с buildRoute=1
#   3. Обучает модель (BC, warm-start от s5focus2)
#   4. Печатает итоговые метрики

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from arent import dataset, paths, spec, spec5
from arent.dataset import generate
from arent.teachers import DEFAULT_TEACHER
from arent import train as train_mod
from arent import net


def main():
    parser = argparse.ArgumentParser(description="Generate route dataset and train")
    parser.add_argument("--count", type=int, default=400, help="Number of samples")
    parser.add_argument("--seed", type=int, default=7, help="Random seed")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--schema", type=int, default=spec5.SCHEMA, choices=[2, 3, 4, 5])
    args = parser.parse_args()
    
    # Проверка GRID_LETTERS
    if "~" not in spec.GRID_LETTERS:
        print("ERROR: ~ не найден в GRID_LETTERS")
        sys.exit(1)
    print(f"GRID_LETTERS OK: {spec.GRID_LETTERS}")
    
    # Генерация
    print(f"\nГенерация {args.count} примеров...")
    samples, stats = generate(
        count=args.count, seed=args.seed, teacher=DEFAULT_TEACHER,
        include_arenas=True, use_live=True, schema=args.schema,
        build_route=True,
    )
    
    with_route = sum(
        1 for s in samples
        if len(s.get("state", [])) >= 121 and 6.0 in s["state"][-121:]
    )
    print(f"Готово: {len(samples)} примеров, из них с маршрутом: {with_route} ({with_route*100//max(len(samples),1)}%)")
    
    if not samples:
        print("ERROR: нет примеров")
        sys.exit(1)
    
    # Сохранение
    ts = time.strftime("%Y%m%d_%H%M%S")
    name = f"route_s{args.schema}_{ts}"
    path = os.path.join(paths.samples_dir(), f"{name}.jsonl")
    os.makedirs(paths.samples_dir(), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"Сохранено: {path}")
    
    # Обучение
    print(f"\nОбучение BC ({args.epochs} эпох)...")
    cfg = net.default_config()
    cfg.schema = args.schema
    result = train_mod.run(
        name=f"route_s{args.schema}_v1",
        dataset_name=path,
        cfg=cfg,
        kind="torch",
        epochs=args.epochs,
        warm="s5focus2",
        device="cpu",
    )
    
    print(f"\nГотово! Модель: {result.get('model_best') or result.get('model')}")


if __name__ == "__main__":
    import json
    main()
